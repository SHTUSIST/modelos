"""Own and reap client subtrees before a guest reservation is released."""

from contextlib import contextmanager
import json
import os
import ctypes
import signal
import subprocess
import threading
from pathlib import Path
import time


def own_descendants():
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "Cannot own client descendants")


def stop_group(child, grace=3):
    # Do this even if the parent exited: an orphaned loadgen may still own pgid.
    def send(number):
        try:
            os.killpg(child.pid, number)
            return True
        except ProcessLookupError:
            return False

    if send(signal.SIGTERM):
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if child.poll() is not None:
                reap_group(child.pid)
            if not send(0):
                break
            time.sleep(0.02)
        send(signal.SIGKILL)
    child.wait(timeout=grace)
    deadline = time.monotonic() + grace
    while send(0) and time.monotonic() < deadline:
        reap_group(child.pid)
        time.sleep(0.02)
    reap_group(child.pid)
    if send(0):
        raise RuntimeError("Client process group could not be reaped")


def reap_group(group):
    while True:
        try:
            pid, _ = os.waitpid(-group, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


@contextmanager
def client_group(command, **options):
    own_descendants()
    child = subprocess.Popen(command, start_new_session=True, **options)
    try:
        yield child
    finally:
        stop_group(child)


def run_client(command, *, timeout, **options):
    with client_group(command, **options) as child:
        code = child.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, command)


GUEST_FATAL_MARKERS = (
    "ROLE_RUNTIME_ERROR", "ROLE_EXCEPTION", "M3_BOOT_END status=-",
    "Kernel panic", "X64 Exception Type", "ROLE_NO_MADT", "ROLE_AP_FAILED",
    "ROLE_GPU_IMAGE_ERROR", "ROLE_GPU_BOOT_ERROR", "ROLE_GPU_OWNER_ERROR",
    "M6_NATIVE_FAIL",
)


class GuestFault(BaseException):
    pass


class GuestFaultWatch:
    """Interrupt blocked HTTP/client waits when the guest reports a fatal error.

    The main thread owns the signal handler and all teardown. The observer
    only tails new log bytes, records the fault, and notifies that owner.

    `receipt` is the image update state. A fault during an update waits for
    its outcome. Output before `log_start` came from an image since removed.
    """
    def __init__(self, path, receipt=None):
        self.path = Path(path)
        self.receipt = receipt
        self.stop = threading.Event()
        self.error = None
        self.thread = None

    def start(self):
        self.previous = signal.getsignal(signal.SIGUSR1)
        signal.signal(signal.SIGUSR1, self.interrupt)
        self.thread = threading.Thread(target=self.observe, daemon=True)
        self.thread.start()
        return self

    def interrupt(self, number, frame):
        raise GuestFault(self.error["error"])

    def observe(self):
        from eval.result import save
        try:
            with self.path.open("rb") as source:
                pending, held = b"", None
                while not self.stop.is_set():
                    chunk = source.read(65536)
                    if not chunk:
                        self.stop.wait(0.1)
                        if held is None:
                            continue
                    pending += chunk
                    if self.receipt:
                        update = json.loads(self.receipt.read_text())
                        pending = pending[max(0, update["log_start"] - source.tell() + len(pending)):]
                    text = pending.decode(errors="replace")
                    marker = next((m for m in GUEST_FATAL_MARKERS if m in text), None)
                    if marker:
                        at = text.index(marker)
                        line = text[text.rfind("\n", 0, at)+1:].split("\n", 1)[0][-3000:]
                        fault = dict(error=f"Guest fatal marker {marker}: {line}",
                                     marker=marker, log=str(self.path), offset=source.tell())
                        if not self.receipt or update.get("undo", {}).get("phase") != "pending":
                            self.error = fault
                            break
                        if held is None:
                            held = fault
                            save(self.path.parent / "guest-fault.json", dict(fault, update_pending=True))
                        continue
                    held = None
                    pending = pending[-4096:]
        except Exception as error:
            self.error = dict(error=f"Guest log monitor failed for {self.path}: {error}", log=str(self.path))
        if self.error is not None:
            save(self.path.parent / "guest-fault.json", self.error)
            if not self.stop.is_set():
                os.kill(os.getpid(), signal.SIGUSR1)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            signal.signal(signal.SIGUSR1, self.previous)
            self.thread = None
