# SPDX-License-Identifier: MIT
"""Decide whether an existing ModelOS guest can take a new vmlinux.

The guest is trusted. Refuse changed device-state decoders, boot assumptions,
or disk inputs before publishing any candidate. No device access is needed.
"""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COLD = (
    "os/boot/", "kernel/", "os/gpu/bootstrap", "os/gpu/device.rs",
    "os/gpu/device/restore.rs", "os/gpu/device/channels.rs", "os/gpu/device/space.rs",
    "os/gpu/device/events.rs", "os/gpu/device/warm.rs", "os/gpu/gsp.rs", "os/gpu/channel.rs", "os/gpu/page_tables",
    "os/gpu/fault_buffer.rs", "os/gpu/access.rs", "os/gpu/notification.rs",
    "os/pci.rs", "os/platform/handoff.rs", "os/platform/replace.rs",
    "os/platform/update.rs", "os/image/activation/retention.rs", "os/image/boot_memory.rs", "os/platform/entry.rs",
    "os/platform/processor.rs", "kernels/capture/", "tools/build.py", ".cargo/",
    "rust-toolchain.toml",
    # A warm build cannot rewrite the Image records this encoder produces.
    "tools/arch/",
)


WEIGHTS = ("os/image/activation/", "os/memory/", "os/disk/weights", "os/image/boot", "models/")


@contextmanager
def serving(build, image_store):
    """Pin all published disks without pinning the relinkable ELF."""
    from kernels.capture.image.disk import retain_images
    with build.with_name(build.name + ".lock").open("a") as disks:
        fcntl.flock(disks, fcntl.LOCK_SH)
        with retain_images(image_store):
            yield


@contextmanager
def writer(build, warm):
    """Take the disk lease before queuing for the sole compiler and linker.

    The serving process and warm links share the outer lease. A cold build
    cannot hold the writer while waiting for the serving process to exit.
    Readers of the ELF take both leases through tools.paths.build_locks.
    """
    with build.with_name(build.name + ".lock").open("a") as disks:
        fcntl.flock(disks, fcntl.LOCK_SH if warm else fcntl.LOCK_EX)
        with (build / ".writer.lock").open("a") as compiler:
            fcntl.flock(compiler, fcntl.LOCK_EX)
            with artifact_write(build):
                # A failed or interrupted build must leave no selectable ELF.
                for name in ("warm-build.json", "warm-runtime.json", "warm.elf"):
                    (build / name).unlink(missing_ok=True)
                if not warm:
                    # This build links its own vmlinux.
                    (build / "vmlinux.cold").unlink(missing_ok=True)
            yield


@contextmanager
def warm_link(build):
    """Move a new vmlinux to warm.elf and put the cold one back, also on failure.

    A reused cold build does not link again, and its boot job reads vmlinux.
    """
    elf, cold = build / "vmlinux", build / "vmlinux.cold"
    # A saved copy means an earlier warm build was killed during its link.
    if elf.exists() and not cold.exists():
        elf.replace(cold)
    elf.unlink(missing_ok=True)
    try:
        yield
    finally:
        if elf.exists():
            elf.replace(build / "warm.elf")
        if cold.exists():
            cold.replace(elf)


@contextmanager
def artifact_write(build):
    """Called under writer(), excluding ELF readers in both build modes."""
    with (build / ".build.lock").open("a") as files:
        fcntl.flock(files, fcntl.LOCK_EX)
        yield


def dirty_paths(revision):
    """Freeze staged, unstaged, deleted and untracked paths against the named source."""
    names = []
    for command in (["diff", "--name-only", "--no-renames", "-z", revision, "--"],
                    ["ls-files", "--others", "--exclude-standard", "-z"]):
        output = subprocess.check_output(["git", *command], cwd=ROOT)
        names.extend(os.fsdecode(n) for n in output.split(b"\0") if n)
    return sorted(set(names))


def dirty(runtime):
    """Read new exact paths or recover both rename endpoints in older receipts."""
    names = runtime.get("dirty_paths")
    if isinstance(names, list) and all(isinstance(n, str) and n for n in names):
        return names
    status = runtime.get("source_status")
    if not isinstance(status, str):
        raise ValueError("Cold boot required: unknown source status")
    result = list(runtime.get("source_untracked_diff", {}))
    for row in status.splitlines():
        if len(row) < 4 or row[2] != " " or '"' in row[3:]:
            raise ValueError("Cold boot required: ambiguous source status")
        result.extend(row[3:].split(" -> "))
    return result


def touches(path, sensitive):
    # Older git status output collapsed untracked directories.
    return path.startswith(sensitive) or (path.endswith("/") and any(p.startswith(path) for p in sensitive))


def cold_reasons(paths, *, flags_changed=False, disks_changed=False):
    """Report every cold-only change, including both sides of renames."""
    reasons = [p for p in paths if touches(p, COLD)]
    if flags_changed:
        reasons.append("build flags")
    if disks_changed:
        reasons.append("attached disks or boot inputs")
    return reasons


def changes(old, new):
    """Return repository paths changed between two commits."""
    def commit(rev):
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"],
            cwd=ROOT, text=True).strip()

    names = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", commit(old), commit(new), "--"],
        cwd=ROOT)
    return [os.fsdecode(name) for name in names.split(b"\0") if name]


def plan_build(prior, current, flags):
    """Compare the running image's retained cold receipt to the proposed build."""
    old = prior.get("reuse_state")
    if not prior.get("pass_") or not old:
        return dict(application="restart-required", reason="no reusable cold build receipt")
    runtime = prior["runtime"]
    names = changes(prior["repo"], current["source"]["commit"])
    names.extend(dirty(runtime))
    names.extend(dirty(flags))
    reasons = cold_reasons(names,
        flags_changed=any(runtime.get(k) != flags[k] for k in ("cargo_features", "rustflags", "compiler")),
        disks_changed=any(old.get(k) != current.get(k) for k in ("inputs", "linux")))
    if reasons:
        return dict(application="restart-required", reason=", ".join(reasons))
    reload = [p for p in names if touches(p, WEIGHTS)]
    if reload:
        return dict(application="warm-reload", reason=", ".join(reload))
    return dict(application="warm-reuse", reason="compatible inputs, subject to exact device placement")


def check_build(prior, current, flags):
    plan = plan_build(prior, current, flags)
    if plan["application"] == "restart-required":
        raise ValueError("Cold boot required: " + plan["reason"])
    return plan["application"] == "warm-reuse"


def check_entry(elf):
    """Accept only a role link that enters startup_64, including its physical alias."""
    import struct
    with elf.open("rb") as stream:
        header = stream.read(64)
    if len(header) != 64 or header[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("Expected a little-endian ELF64 vmlinux")
    entry, = struct.unpack_from("<Q", header, 24)
    symbols = subprocess.check_output(
        ["nm", "--defined-only", "--format=posix", elf], text=True)
    starts = {int(line.split()[2], 16) for line in symbols.splitlines()
              if line.startswith("startup_64 ")}
    if len(starts) != 1 or not (starts & {entry, entry + 0xffffffff80000000}):
        raise ValueError("Cold boot required: vmlinux entry is not startup_64")
