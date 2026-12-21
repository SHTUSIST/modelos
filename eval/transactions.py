# SPDX-License-Identifier: MIT
"""Single-writer Unit transactions. Each inverse must tolerate an unstarted apply
and a repeated undo, including process death between undo and journal sync.
"""
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import tempfile


def order(units):
    """Validate even inactive dependencies before a transaction touches state."""
    ready, visiting = [], set()

    def visit(name):
        if name in ready:
            return
        if name not in units or name in visiting:
            raise ValueError(f'missing or cyclic Unit dependency: {name}')
        visiting.add(name)
        unit = units[name]
        if not all(callable(getattr(unit, k, None)) for k in ('prepare', 'apply', 'undo', 'restored')):
            raise ValueError(f'incomplete Unit: {name}')
        for dependency in unit.requires:
            visit(dependency)
        visiting.remove(name)
        ready.append(name)

    for name in units:
        visit(name)
    return ready


class Transactions:
    """Use one private journal for one managed target across controller restarts."""

    def __init__(self, journal, target, units):
        self.path = Path(journal)
        self.target = target
        self.units = units
        self.order = order(units)
        self.lock = None

    def __enter__(self):
        if self.lock is not None:
            raise RuntimeError('already open')
        self.lock = self.path.with_name(self.path.name + '.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                data = json.loads(self.path.read_text())
            except FileNotFoundError:
                data = dict(version=1, target=self.target, pending=[], retained=[])
            if data['version'] != 1 or data['target'] != self.target:
                raise ValueError('journal version or target mismatch')
            self.data = data
            self._recover()
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        self.lock.close()
        self.lock = None

    def _save(self, **changes):
        data = dict(self.data, **changes)
        encoded = json.dumps(data, allow_nan=False)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, mode='w', delete=False) as f:
            try:
                f.write(encoded)
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name, self.path)
                self.data = json.loads(encoded)
                directory = os.open(self.path.parent, os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                Path(f.name).unlink(missing_ok=True)

    def _recover(self):
        while pending := self.data['pending']:
            name, action, undo = pending[-1]
            unit = self.units[name]
            unit.undo(action, deepcopy(undo))
            if unit.restored(action, deepcopy(undo)) is not True:
                raise RuntimeError(f'undo readback failed for {name}.{action}')
            self._save(pending=pending[:-1])

    def _idle(self):
        if self.lock is None or self.data['pending']:
            raise RuntimeError('open an idle journal first')

    def rollback(self):
        self._idle()
        if not self.data['retained']:
            raise ValueError('no retained change')
        history = self.data['retained']
        self._save(pending=history[-1], retained=history[:-1])
        self._recover()

    def rollback_all(self):
        """Make the entire reverse sequence durable before its first effect."""
        self._idle()
        history = self.data['retained']
        if history:
            self._save(pending=[record for trial in history for record in trial], retained=[])
            self._recover()

    def run(self, changes, evaluate):
        """Each accepted change has its own undo point, newest first."""
        self._idle()
        plan = {}
        for name, action, payload in changes:
            if name not in self.units or action not in self.units[name].actions or name in plan:
                raise ValueError(f'unknown or repeated Unit action: {name}.{action}')
            plan[name] = action, payload
        if not plan:
            raise ValueError('empty transaction')
        try:
            for name in self.order:
                if name not in plan:
                    continue
                action, payload = plan[name]
                unit = self.units[name]
                undo = unit.prepare(action, payload)
                if not isinstance(undo, dict) or not undo:
                    raise ValueError(f'no inverse for {name}')
                self._save(pending=[*self.data['pending'], (name, action, undo)])
                # Plugins must never hold a reference into the durable undo stack.
                unit.apply(action, payload, deepcopy(self.data['pending'][-1][2]))
            if evaluate() is True:
                self._save(retained=[*self.data['retained'], self.data['pending']], pending=[])
                return True
            return False
        finally:
            self._recover()
