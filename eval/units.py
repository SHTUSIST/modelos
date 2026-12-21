# SPDX-License-Identifier: MIT
"""Runtime Units for a trusted ModelOS control URL and a single writer.

Journal operator intent. Policy-derived shares may change during a trial.
Undo cannot rewind requests, restore previous cache contents or unsend output.
The caller must own all management writes for this guest boot. A generation
cannot distinguish our lost reply from a different writer's successful upload.
"""
from contextlib import closing
from http.client import HTTPConnection, HTTPSConnection
import json
from pathlib import Path
import time
from urllib.parse import urlencode, urlsplit


def _request(url, data=None):
    target = urlsplit(url)
    client = HTTPSConnection if target.scheme == "https" else HTTPConnection
    with closing(client(target.hostname, target.port, timeout=10)) as conn:
        conn.request("GET" if data is None else "POST", target.path, data,
                     {"Content-Type": "application/octet-stream"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"control request returned {response.status}")
            return json.load(response)


def _state(schema, keys):
    """Do not pin an automatically computed share by replaying its byte count."""
    state = {key: schema[key]["value"] for key in keys}
    for tier in ("vram", "ram"):
        share, auto = tier + "_share", tier + "_auto"
        if share in state or auto in state:
            state[auto] = schema[auto]["value"]
            if state[auto]:
                state.pop(share, None)
            else:
                state[share] = schema[share]["value"]
    return state


def _patch(schema, patch):
    if not patch:
        raise ValueError("empty patch")
    for key, value in patch.items():
        if (key not in schema or type(value) is not int
                or not schema[key]["min"] <= value <= schema[key]["max"]):
            raise ValueError(f"invalid tuning parameter {key}")
    before = _state(schema, patch)
    after = dict(patch)
    for tier in ("vram", "ram"):
        share, auto = tier + "_share", tier + "_auto"
        if share in patch:
            if patch.get(auto):
                raise ValueError("cannot fix an automatic share")
            after[auto] = 0
        elif patch.get(auto) == 0:
            after[share] = schema[share]["value"]
    return before, after


def _revision(snapshot):
    revision = snapshot.get("revision")
    if type(revision) is not int or not 0 <= revision < 2**64:
        raise RuntimeError("guarded tuning unavailable")
    return revision


def _intent(record, snapshot, rollback):
    """Return exactly one fenced write, or None if recovery already finished."""
    revision, original = _revision(snapshot), record["revision"]
    before, after = record["before"], record["after"]
    current = _state(snapshot["parameters"], before)
    if revision == original and current == before:
        # A delayed original POST may still arrive. Compete for its revision.
        patch = {} if rollback else after
    elif rollback and revision > original and current == before:
        return None
    elif rollback and revision > original and current == after:
        # Later Units may already have applied and unwound on this same guest.
        patch = {**before, **record.get("grants", {})}
    else:
        raise RuntimeError("tuning conflict")
    return urlencode({"_revision": revision, **patch}).encode()


def _transition(prior, now):
    """Classify the sole successor including a lost upload or rollback reply."""
    expected = prior["latest"] + 1
    if now == prior:
        return "unstarted"
    if now["latest"] == expected:
        if now["active"] == prior["active"]:
            if now["queued"] == expected:
                return "pending"
            if not now["queued"] and expected in (now.get("failed"), now.get("rolled_back")):
                return "original"
        if not now["queued"] and now["active"] == expected and now["previous"] == prior["active"]:
            return "installed"
    raise RuntimeError("policy generation conflict")


class Runtime:
    def __init__(self, root, instance, name, requires, prefixes=()):
        self.root, self.instance, self.name = root, instance, name
        self.requires, self.prefixes = requires, prefixes
        self.owner = name == "scheduler"
        self.actions = (("patch",) if prefixes else ()) + (("replace",) if name in ("policy", "scheduler") else ())
        self.target = f"{root}/tuning/{instance}"
        self.object_url = root + ("/owner-object" if self.owner else f"/policy-object/{instance}")

    def snapshot(self):
        response = _request(self.target)
        if not response.get("accepted"):
            raise RuntimeError(f"settings unavailable: {response}")
        return response

    def parameters(self):
        return self.snapshot()["parameters"]

    def _accepts(self, key):
        return any(not p or key == p or (p.endswith(".") and key.startswith(p)) for p in self.prefixes)

    def _available(self, prior):
        return (not prior["queued"] and not prior.get("can_rollback")
                and prior["previous"] == (None if self.owner else 0)
                and prior["latest"] < 2**64 - 1)

    def description(self, snapshot=None):
        """Report only actions the connected guest can currently journal."""
        if snapshot is None:
            snapshot = self.snapshot()
        actions = []
        try:
            if ("patch" in self.actions and _revision(snapshot) < 2**64 - 2
                    and any(map(self._accepts, snapshot["parameters"]))):
                actions.append("patch")
        except RuntimeError:
            pass  # older read-only discovery response
        if "replace" in self.actions:
            try:
                if self._available(self._status()):
                    actions.append("replace")
            except RuntimeError:
                pass
        return dict(requires=self.requires, actions=tuple(actions))

    def _status(self):
        row = _request(self.object_url)
        if self.owner:
            if "previous" not in row or "rolled_back" not in row:
                raise RuntimeError("owner rollback unsupported")
            return dict(latest=row["ticket"], active=row["active"], previous=row["previous"],
                        queued=row["ticket"] if row["state"] == "staged" else 0,
                        failed=row["rejected"], rolled_back=row["rolled_back"])
        if not row.get("accepted") or "can_rollback" not in row:
            raise RuntimeError("guarded Instance policy replacement unavailable")
        return row

    def prepare(self, action, payload):
        if action not in self.actions:
            raise ValueError(f"unsupported {self.name} action")
        record = dict(target=self.target, unit=self.name, action=action)
        if action == "patch":
            if not all(map(self._accepts, payload)):
                raise ValueError(f"parameter outside {self.name}")
            snapshot = self.snapshot()
            revision = _revision(snapshot)
            if revision >= 2**64 - 2:
                raise RuntimeError("no remaining revision for undo")
            before, after = _patch(snapshot["parameters"], payload)
            # The automatic grant is not operator intent, but leaving the trial
            # byte count live until the next publication can distort admission.
            grants = {tier + "_share": snapshot["parameters"][tier + "_share"]["value"]
                      for tier in ("ram", "vram") if before.get(tier + "_auto") == 1}
            return dict(record, before=before, after=after, revision=revision, grants=grants)
        path = Path(payload["path"])
        if set(payload) != {"path"} or not path.is_file() or not 0 < path.stat().st_size <= 4 << 20:
            raise ValueError("expected one trusted policy object")
        prior = self._status()
        if not self._available(prior):
            raise RuntimeError("pending replacement or occupied rollback slot")
        return dict(record, prior=prior)

    def _check(self, action, record):
        if (record.get("target"), record.get("unit"), record.get("action")) != (self.target, self.name, action):
            raise ValueError("undo record belongs to a different control target")

    def _write(self, record, rollback):
        deadline = time.monotonic() + 10
        snapshot = self.snapshot()
        while time.monotonic() < deadline:
            data = _intent(record, snapshot, rollback)
            if data is None:
                return
            revision = snapshot["revision"]
            reply = _request(self.target, data)
            snapshot = self.snapshot()
            current = _revision(snapshot)
            if reply.get("accepted") is True:
                expected = record["before" if rollback else "after"]
                if (_revision(reply) != revision + 1 or current != revision + 1
                        or _state(snapshot["parameters"], expected) != expected):
                    raise RuntimeError("tuning readback mismatch")
                return
            if rollback and revision == record["revision"] and current > revision:
                continue  # original POST won the race against the barrier
            if reply.get("error") != 2 or current != revision:
                raise RuntimeError("tuning rejected or stale")
            time.sleep(.05)
            snapshot = self.snapshot()
            if _revision(snapshot) != revision:
                raise RuntimeError("tuning changed during retry")
        raise TimeoutError("tuning did not reach its Step boundary")

    def apply(self, action, payload, undo):
        self._check(action, undo)
        if action == "patch":
            return self._write(undo, False)
        prior = undo["prior"]
        with Path(payload["path"]).open("rb") as stream:
            data = stream.read((4 << 20) + 1)
        if not 0 < len(data) <= 4 << 20:
            raise ValueError("invalid policy object size")
        if self._status() != prior:
            raise RuntimeError("replacement conflict")
        url = self.object_url + f'/{prior["latest"]}'
        reply = _request(url, data)
        if not reply.get("accepted") or reply["ticket" if self.owner else "update"] != prior["latest"] + 1:
            raise RuntimeError("replacement refused")
        self._wait(prior, False)

    def undo(self, action, undo):
        self._check(action, undo)
        if action == "patch":
            return self._write(undo, True)
        self._wait(undo["prior"], True)

    def restored(self, action, undo):
        """Read back intent or the prior mapping before releasing an inverse."""
        self._check(action, undo)
        if action == "patch":
            return _intent(undo, self.snapshot(), True) is None
        return _transition(undo["prior"], self._status()) == "original"

    def _wait(self, prior, rollback):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = _transition(prior, self._status())
            if state == ("original" if rollback else "installed"):
                return
            if state == "original":
                raise RuntimeError("replacement failed")
            if rollback:
                verb = "cancel" if state == "unstarted" else "rollback"
                path = f"owner-{verb}" if self.owner else f"policy-{verb}/{self.instance}"
                _request(f'{self.root}/{path}/{prior["latest"] + 1}', b"")
            time.sleep(.05)
        raise TimeoutError("policy did not reach its Step boundary")


def units(url, instance, manifest=None):
    """Component dependencies order changes. Use tuning for a single joint write."""
    if type(instance) is not int or not 1 <= instance < 2**64:
        raise ValueError("expected a positive Instance ID")
    target = urlsplit(url)
    if (target.scheme not in ("http", "https") or not target.hostname
            or target.username is not None or target.query or target.fragment):
        raise ValueError("expected a ModelOS HTTP endpoint")
    root = url.rstrip("/") + "/modelos/control"
    from eval.transactions import order

    if manifest is None:  # Older images did not publish their adapter table.
        manifest = json.loads((Path(__file__).resolve().parents[1] / "os/adapters.json").read_text())
    if not isinstance(manifest, dict) or "tuning" not in manifest:
        raise ValueError("missing tuning adapter")
    result = {}
    for name, spec in manifest.items():
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(spec, list) or len(spec) != 2
                or not all(isinstance(row, list) and all(isinstance(x, str) for x in row)
                           and len(set(row)) == len(row) for row in spec)):
            raise ValueError("invalid adapter declaration")
        requires, prefixes = spec
        if not prefixes or (prefixes != [""] if name == "tuning" else "" in prefixes):
            raise ValueError(f"invalid scope for {name}")
        result[name] = Runtime(root, instance, name, tuple(requires), tuple(prefixes))
    order(result)
    return result
