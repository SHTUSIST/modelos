#!/usr/bin/env python3
"""Frozen ModelOS evaluation launcher, docs/osdi/plan.md v2.

with launch(old_qemu_argv, run_dir, profile='small') as vm:
    # Direct TCP: vm.host == 10.0.2.15; guest ports have no host forwarding.
    with vm.client_affinity(): ...

The caller owns readiness, requests and result markers. This module owns the
GPU reservation (including an inherited lease), QEMU, tap and affinities.
"""

import contextlib
import fcntl
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import tempfile
import time
from pathlib import Path
from tools.paths import paths
from eval.memory import Admission, QEMU_OVERHEAD_MIB, payload_memory_mib
from eval.process import GuestFaultWatch

HOST_CPUS = set(range(20, 24))
# Every model and cache disk runs uncached on io_uring, with its virtqueues
# spread over this many iothreads: one thread per queue keeps a 4-queue
# device's completions off a single thread's CPU, which is what a load at the
# PCIe 5.0 x4 line needs (operator 325/327).
IO_THREADS = 4


def monitor_socket(run_dir):
    """Keep long cold-sample job names within Linux's UNIX socket limit."""
    path = Path(run_dir) / 'eval-qmp.sock'
    if len(str(path).encode()) < 108:
        return path, None
    directory = tempfile.TemporaryDirectory(prefix='modelos-qmp-')
    return Path(directory.name) / 'qmp.sock', directory


def io_threads(count, prefix):
    """`-object iothread` pairs for `count` threads named `<prefix>0..`."""
    return [item for index in range(count)
            for item in ("-object", f"iothread,id={prefix}{index}")]


def disk_device(driver, drive, prefix, threads, queues, **extra):
    """A virtio-blk device whose `queues` virtqueues are spread over
    `threads` iothreads.

    The mapping is a JSON array property, so the device is given in QEMU's
    full-JSON form: the flat `key=value,key=value` syntax splits on the
    commas inside it and cannot carry an array.
    """
    import json as _json
    mapping = [{"iothread": f"{prefix}{index}"}
               for index in range(min(threads, queues))]
    return _json.dumps({"driver": driver, "drive": drive, "num-queues": queues,
                        "queue-size": 1024, "iothread-vq-mapping": mapping, **extra})
PROFILES = {"small": 8, "offload": 20, "cpu-only": 8}
DEVICES = ("0000:02:00.0", "0000:02:00.1")
DEFAULT_DISK = paths["default_disk"]


def local_timing_copy(source, writable=False):
    """Stage non-Image inputs and private writable cache media locally.

    Model and boot Images retain their single canonical disk. Writable cache
    outputs are separate per-run evidence, never aliases of immutable inputs.
    """
    source = Path(source).resolve()
    if not writable and source.is_file():
        with source.open("rb") as image:
            if image.read(8) in (b"MOSNAT01", b"MOSFLC01", b"MOSGPU01"):
                return source
            image.seek(512)
            if image.read(8)==b"EFI PART":
                return source # the one canonical boot/model GPT, never a copy.
    if not source.is_relative_to(paths["workspace"]):
        return source
    base=paths["local_timing"]/("writable" if writable else "inputs")
    target=base/source.relative_to("/")
    base.mkdir(parents=True,exist_ok=True)
    with (paths["local_timing"]/".copy.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=source.stat()
        if source.is_file():
            if target.exists():
                held=target.stat()
                if (held.st_size,held.st_mtime_ns)==(state.st_size,state.st_mtime_ns):
                    return target
            legacy=base/"__".join(source.parts[1:])
            if not writable and not target.exists() and legacy.is_file():
                held=legacy.stat()
                if (held.st_size,held.st_mtime_ns)==(state.st_size,state.st_mtime_ns):
                    target.parent.mkdir(parents=True,exist_ok=True)
                    os.link(legacy,target)
                    return target
            required=state.st_blocks*512
        else:
            required=0
            for directory,_,names in os.walk(source):
                for name in names:
                    entry=Path(directory)/name
                    if entry.is_symlink():continue
                    current=entry.stat()
                    destination=target/entry.relative_to(source)
                    held=destination.stat() if destination.is_file() else None
                    if held is None or (current.st_size,current.st_mtime_ns)!=(held.st_size,held.st_mtime_ns):
                        required+=current.st_blocks*512
        capacity=shutil.disk_usage(paths["local_timing"])
        if capacity.free<required:
            raise SetupError(f"Local timing copy needs {required} bytes; available {capacity.free}: {source}")
        target.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():
            target.mkdir(exist_ok=True)
            # A read root may be a repository; its history is not an input the
            # guest reads, and copying it per submission cost 90 MB each time.
            subprocess.run(["rsync","-aHS","--delete","--exclude=.git/",
                            "--",str(source)+"/",str(target)+"/"],check=True)
        else:
            temporary=target.with_name(f"{target.name}.{os.getpid()}")
            try:
                subprocess.run(["cp","--sparse=always","--",str(source),str(temporary)],check=True)
                os.utime(temporary,ns=(state.st_atime_ns,state.st_mtime_ns))
                os.replace(temporary,target)
            finally:
                temporary.unlink(missing_ok=True)
    return target


FIRMWARE = paths["firmware"]
STOP = paths["gpu_recovery_marker"]


class SetupError(RuntimeError):
    pass


def require_disk_headroom():
    # Copy admission checks its actual allocation below; a percentage of the
    # whole host disk is unrelated to an already resident model/cache.
    if shutil.disk_usage("/").free == 0:
        raise SetupError("GPU job storage is full")


def warm_devices(primary, root=Path('/sys/bus/pci/devices')):
    """Only an explicitly named NVIDIA display controller and its companion audio."""
    import re
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.0', primary):
        raise SetupError("expected a full PCI address ending in .0")
    result = []
    for address, kinds in ((primary, (0x0300, 0x0302)), (primary[:-1] + "1", (0x0403,))):
        slot = root / address
        if result and not slot.exists():
            break
        if (int((slot/"vendor").read_text(), 16) != 0x10de
                or int((slot/"class").read_text(), 16) >> 8 not in kinds):
            raise SetupError("unexpected function at " + address)
        result.append(address)
    return tuple(result)


def vendor(primary=DEVICES[0]):
    with Path(f"/sys/bus/pci/devices/{primary}/config").open("rb", buffering=0) as f:
        value = f.read(2)
    if len(value) != 2:
        raise SetupError("Cannot read real GPU PCI vendor")
    return int.from_bytes(value, "little")


def requested_role_memory(build):
    """The role-guest size a launcher passes, from a build receipt.

    An explicit request is passed as asked, so the launcher launches it exactly. With no request, the
    receipt's resolved `required_memory_mib` is passed, because that is the size the Image's fixed
    physical inputs need -- passing `requested` alone launched 32 GiB for a guest whose computed
    requirement was 45056 (a lane Turn92). None means the receipt resolved nothing, so the legacy
    default applies.
    """
    receipt = build or {}
    return receipt.get('requested_memory_mib') or receipt.get('required_memory_mib')


@contextlib.contextmanager
def client_affinity():
    previous = {}
    # A thread created during the context has no saved mask; it was created
    # under this process, so the entry mask of the main thread restores it.
    entry = os.sched_getaffinity(0)
    for task in Path("/proc/self/task").iterdir():
        try:
            tid = int(task.name)
            previous[tid] = os.sched_getaffinity(tid)
            os.sched_setaffinity(tid, HOST_CPUS)
        except ProcessLookupError:
            pass
    try:
        yield
    finally:
        fallback = previous.get(os.getpid(), entry)
        for task in Path("/proc/self/task").iterdir():
            try:
                os.sched_setaffinity(int(task.name), previous.get(int(task.name), fallback))
            except ProcessLookupError:
                pass


def normalize(command):
    """Keep only boot payload/shares from an old argv; strip all setup policy."""
    while command and Path(command[0]).name in ("setpriv", "taskset"):
        command = command[3:]
    if command and Path(command[0]).name == "prlimit" and command[1:3] == ["--as=unlimited", "--"]:
        command = command[3:]
    result = []
    disk = None
    i = 1
    while i < len(command):
        key = command[i]
        if key in ("-S", "-no-reboot", "-nodefaults"):
            i += 1
            continue
        if i + 1 >= len(command):
            raise SetupError("Unsupported argument without value: " + key)
        value = command[i + 1]
        i += 2
        if key in (
            "-machine",
            "-accel",
            "-cpu",
            "-smp",
            "-m",
            "-display",
            "-monitor",
            "-serial",
            "-net",
            "-netdev",
            "-qmp",
        ):
            continue
        if key == "-global" and value.startswith("q35-pcihost.pci-hole64-size="):
            continue
        if key == "-object" and value.startswith(("iothread,", "memory-backend-")):
            continue
        if key == "-drive":
            if "if=pflash" in value:
                continue
            fields = dict(part.split("=", 1) for part in value.split(",") if "=" in part)
            if fields.get("format") != "raw":
                raise SetupError("Timing disk must be raw")
            if disk is not None:
                raise SetupError(
                    "Use one timing disk; additional boot devices need an explicit adapter"
                )
            disk = Path(fields["file"])
            continue
        if key == "-device" and value.startswith(
            ("vfio-pci,", "virtio-net-pci,", "virtio-blk-pci,", '{"driver": "virtio-blk-pci"', '{"driver":"virtio-blk-pci"')
        ):
            continue
        result.extend([key, value])
    return result, disk


class Guest:
    host = "10.0.2.15"

    def __init__(
        self,
        command,
        run_dir,
        profile="small",
        timing_disk=None,
        gpu=True,
        guest_host=None,
        tap_host=None,
        role_memory_mib=None,
        # None means "not asked": the legacy default applies. An explicit MiB count is honoured
        # exactly -- the build receipt already refused it if it cannot hold the Image's occupied
        # boot physical ranges, so a second floor here gave a 24 GiB request a 32 GiB guest (DMA).
        no_disk=False,
        firmware_disk=None,
        nvme=False,
        recovery_health=False,
        data_disks=(),
        writable_disks=(),
    ):
        if profile not in PROFILES:
            raise SetupError("Unknown guest profile")
        self.cpu_only = profile == "cpu-only"
        self.role_memory_mib = role_memory_mib
        self.gpu = bool(gpu and not self.cpu_only)
        self.gpu_devices = DEVICES
        if self.gpu and os.environ.get("MODELOS_WARM") == "1" and "MODELOS_WARM_GPU" in os.environ:
            self.gpu_devices = warm_devices(os.environ["MODELOS_WARM_GPU"])
        self.recovery_health = recovery_health
        self.host = str(ipaddress.IPv4Address(guest_host or "10.0.2.15"))
        self.tap_host = str(ipaddress.IPv4Interface(tap_host or "10.0.2.2/24"))
        if ipaddress.IPv4Address(self.host) not in ipaddress.IPv4Interface(self.tap_host).network:
            raise SetupError("Guest and tap must share a subnet")
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.payload, old_disk = normalize(list(map(str, command)))
        for index,option in enumerate(self.payload[:-1]):
            if option in ("-kernel","-initrd"):
                self.payload[index+1]=str(local_timing_copy(self.payload[index+1]))
        selected_disk = None if no_disk or isinstance(nvme, str) else timing_disk or old_disk or DEFAULT_DISK
        self.disk = Path(selected_disk).resolve() if selected_disk else None
        if self.cpu_only and self.disk and not self.disk.is_file():
            raise SetupError("CPU Image disk must exist")
        if self.disk and not self.disk.is_file():
            raise SetupError("Timing disk does not exist: "+str(self.disk))
        self.data_disks=[local_timing_copy(path) for path in data_disks]
        # A writable disk is a CACHE-only volume (`writable_disks`): the guest writes to its own copy, so
        # an immutable input can be handed in as a source and a run's cache survives the run without the
        # source ever being written. Every plain input disk is exported `readonly=on` (below), which is
        # right for a model and wrong for a cache; `local_timing_copy` already mirrors into local NVMe, so
        # the copy this exports is the writable one and the original inode is untouched.
        self.writable_disks=[local_timing_copy(path, writable=True) for path in writable_disks]
        self.firmware_disk = (Path(firmware_disk).resolve() if firmware_disk else None) if not isinstance(nvme, str) else None
        if self.disk:
            same_device = self.firmware_disk == self.disk
            self.disk = local_timing_copy(self.disk)
            if same_device:
                self.firmware_disk = self.disk
        self.nvme = nvme
        if self.firmware_disk:
            if any(k in ("-kernel", "-initrd", "-append", "-device") for k in self.payload[::2]):
                raise SetupError("Firmware disk boot cannot use injected boot payloads")
            if not self.firmware_disk.is_file():
                # QEMU cannot start with a missing firmware disk; where it
                # lives is the caller's business (quote 157, 162).
                raise SetupError("Firmware disk must be a file")
        self.profile = profile
        # CPU fixture's highest required Image object starts at24GiB;26GiB
        # leaves room for it and firmware. Frozen GPU profiles stay32GiB.
        # A CPU-only guest must fit beside a 32 GiB GPU job on a 60 GB host, so it takes a smaller cap
        # than the 26 GiB the fixture's largest object needs only when the scene asks for it: the
        # scene's profile names the cap ("cpu-only"), or the caller sets MODELOS_CPU_ONLY_MEMORY_MIB.
        cpu_cap = int(os.environ.get("MODELOS_CPU_ONLY_MEMORY_MIB", "0") or 0)
        floor = 26624
        if self.cpu_only and cpu_cap:
            floor = max(4096, min(floor, cpu_cap))
        # Unspecified keeps the legacy default (32 GiB for a role guest, the CPU fixture's floor for a
        # cpu-only one). An explicit count is EXACT: the fit was decided from the Image's occupied boot
        # physical ranges, so a second, larger floor here would hide the request, not enforce it.
        if self.cpu_only:
            # The CPU fixture keeps its floor: a scene cap may lower it, and an explicit request may
            # raise it, exactly as before.
            self.memory_mib = floor if role_memory_mib is None else max(floor, role_memory_mib)
        else:
            self.memory_mib = 32768 if role_memory_mib is None else role_memory_mib
        self.vcpus = PROFILES[profile]
        self.process = None
        self.tap = None
        self.tap_created = False
        self.guard = None
        self.memory_guard = None
        self.log = None
        self.qmp_socket = None
        self.qmp_file = None
        self.qmp_directory = None
        self.warm_monitor = None
        self.warm_overlays = {}
        self.qmp_mutex = threading.RLock()
        self.stop = threading.Event()
        self.watcher = None
        self.fault_watch = None
        self.original = {}
        self.cpu_tids = set()
        self.mutex = threading.RLock()
        self.closed = False
        self.signal_handlers = {}
        self.record = dict(
            gpu=self.gpu,
            tap_host=self.tap_host,
            plan="docs/osdi/plan.md v2",
            profile=profile,
            memory_mib=self.memory_mib,
            vcpu_host_cpus=sorted(os.sched_getaffinity(0))[:self.vcpus],
            io_host_cpus=sorted(HOST_CPUS),
            network="tap/vhost-net; direct guest TCP; no SLIRP",
            host=self.host,
            timing_disk=str(self.disk),
            data_disks=[str(path) for path in self.data_disks],
            writable_disks=[str(path) for path in self.writable_disks],
            cache_devices=[dict(name="vd"+chr(ord("a")+len(self.data_disks)+index+
                    (1 if self.disk and not self.nvme else 0)),path=str(path),bytes=path.stat().st_size)
                for index,path in enumerate(self.writable_disks)],
            vcpus=[],
            io_threads={},
            vhost_threads={},
            start_ns=time.time_ns(),
        )

    @property
    def pid(self):
        return self.process.pid

    @property
    def args(self):
        return self.record["command"]

    def save(self):
        with self.mutex:
            tmp = self.run_dir / "launcher.next"
            tmp.write_text(json.dumps(self.record, indent=2) + "\n")
            tmp.replace(self.run_dir / "launcher.json")

    def qmp(self, execute, arguments=None):
        # One monitor stream: each command retains its own complete reply.
        with self.qmp_mutex:
            if self.qmp_file is None:
                raise SetupError("QMP is not connected")
            body = {"execute": execute}
            if arguments is not None:
                body["arguments"] = arguments
            self.qmp_file.write((json.dumps(body) + "\n").encode())
            while True:
                line = self.qmp_file.readline()
                if not line:
                    raise SetupError("QMP closed")
                reply = json.loads(line)
                if "error" in reply:
                    raise SetupError(str(reply["error"]))
                if "return" in reply:
                    return reply["return"]

    def pin(self, tid, cpus):
        if tid not in self.original:
            self.original[tid] = os.sched_getaffinity(tid)
        os.sched_setaffinity(tid, cpus)
        actual = os.sched_getaffinity(tid)
        if actual != set(cpus):
            raise SetupError(
                f"Affinity blocked for TID {tid}: {sorted(actual)}, need {sorted(cpus)}"
            )

    def host_threads(self):
        """Pin late QEMU workers and kernel vhost workers, not just the main loop."""
        try:
            tasks = list(Path(f"/proc/{self.pid}/task").iterdir())
        except (FileNotFoundError, ProcessLookupError) as error:
            self.record["thread_scan_error"] = repr(error)
            return
        for task in tasks:
            try:
                tid = int(task.name)
                if tid in self.cpu_tids:
                    continue
                self.pin(tid, HOST_CPUS)
                name = (task / "comm").read_text().strip()
                row = dict(name=name, cpus=sorted(os.sched_getaffinity(tid)))
                # Modern vhost workers are CLONE_THREAD tasks inside QEMU. Their comm
                # suffix uses the host PID, which differs from this PID namespace.
                target = "vhost_threads" if name.startswith("vhost-") else "io_threads"
                self.record[target][str(tid)] = row
            except (FileNotFoundError, ProcessLookupError):
                # The task vanished between the scan and its own files.
                self.record["thread_scan_vanished"] = self.record.get("thread_scan_vanished", 0) + 1
        # Older kernels create separate vhost processes with the local PID name.
        if not self.record["vhost_threads"]:
            for task in Path("/proc").iterdir():
                if not task.name.isdecimal():
                    continue
                try:
                    name = (task / "comm").read_text().strip()
                    if name != f"vhost-{self.pid}":
                        continue
                    tid = int(task.name)
                    self.pin(tid, HOST_CPUS)
                    self.record["vhost_threads"][str(tid)] = dict(
                        name=name, cpus=sorted(os.sched_getaffinity(tid))
                    )
                except (FileNotFoundError, ProcessLookupError):
                    continue

    def monitor(self):
        while not self.stop.wait(0.1):
            try:
                with self.mutex:
                    self.host_threads()
                    self.save()
            except BaseException as e:
                self.record["affinity_error"] = repr(e)
                self.save()
                return

    def process_counters(self):
        """Observe startup work without imposing another guest readiness gate."""
        try:
            root=Path(f"/proc/{self.pid}")
            fields=(root/"stat").read_text().rsplit(")",1)[1].split()
            tick_ns=1_000_000_000//os.sysconf("SC_CLK_TCK")
            io=dict(line.split(":",1) for line in (root/"io").read_text().splitlines())
            return dict(monotonic_ns=time.monotonic_ns(),
                user_cpu_ns=int(fields[11])*tick_ns,system_cpu_ns=int(fields[12])*tick_ns,
                minor_faults=int(fields[7]),major_faults=int(fields[9]),
                rss_bytes=int(fields[21])*os.sysconf("SC_PAGE_SIZE"),
                read_bytes=int(io["read_bytes"]),write_bytes=int(io["write_bytes"]))
        except (OSError,ValueError,IndexError,KeyError) as error:
            return dict(error=repr(error))

    def start(self):
        try:
            allowed = os.sched_getaffinity(0)
            need = HOST_CPUS | set(self.record["vcpu_host_cpus"])
            if len(self.record["vcpu_host_cpus"]) != self.vcpus or not need <= allowed:
                raise SetupError(
                    f"Workspace cpuset allows {sorted(allowed)}; profile requires {self.vcpus} vCPUs on {sorted(need)}"
                )
            for path in ["/dev/kvm", "/dev/vhost-net", "/dev/net/tun"]:
                if not os.access(path, os.R_OK | os.W_OK):
                    raise SetupError("Workspace needs read/write " + path)
            gpu_fds = tuple(int(fd) for fd in os.listdir('/proc/self/fd')
                if os.path.realpath('/proc/self/fd/'+fd) == str(paths['gpu_lock'])) if self.gpu else ()
            if self.gpu and not gpu_fds:
                self.guard = paths["gpu_lock"].open("a")
                fcntl.flock(self.guard, fcntl.LOCK_EX)
                gpu_fds = (self.guard.fileno(),)
            if self.gpu and not self.cpu_only:
                require_disk_headroom()
                if vendor(self.gpu_devices[0]) != 0x10DE or (STOP.exists() and not self.recovery_health):
                    raise SetupError(
                        "GPU stop condition; real PCI vendor invalid or shared recovery marker"
                    )
                self.record["recovery_health"] = self.recovery_health
            loader_mib = payload_memory_mib(self.payload)
            self.memory_guard = Admission(
                self.memory_mib + QEMU_OVERHEAD_MIB + loader_mib, "guest"
            ).acquire()
            self.record["loader_memory_mib"] = loader_mib
            self.record["memory_admission"] = self.memory_guard.record
            self.tap = f"mev{os.getpid():x}"[:15]
            subprocess.run(["ip", "tuntap", "add", "dev", self.tap, "mode", "tap"], check=True)
            self.tap_created = True
            subprocess.run(["ip", "addr", "add", self.tap_host, "dev", self.tap], check=True)
            subprocess.run(["ip", "link", "set", self.tap, "up"], check=True)
            # A container OOM can leave an older TAP's connected subnet route.
            # Target this guest through its own TAP; deleting it retires the route.
            subprocess.run(["ip", "route", "replace", self.host + "/32", "dev", self.tap,
                            "src", str(ipaddress.IPv4Interface(self.tap_host).ip)], check=True)
            shutil.copyfile(FIRMWARE / "OVMF_VARS_4M.fd", self.run_dir / "eval-vars.fd")
            qmp, self.qmp_directory = monitor_socket(self.run_dir)
            self.record["qmp_socket"] = str(qmp)
            qmp.unlink(missing_ok=True)
            # One fresh, sealed RAM object for every engine. Populate its
            # pages on the admitted host workers before VFIO pins them, so
            # the registration path does not fault the whole guest serially.
            # Shared backing leaves the host's anonymous THP policy alone.
            self.command = [
                "qemu-system-x86_64",
                "-object",
                f"memory-backend-memfd,id=eval-ram,size={self.memory_mib}M,prealloc=on,prealloc-threads={len(HOST_CPUS)}",
                "-machine",
                # The 2 GiB low-RAM split is named rather than left to qemu's default: the Image's fixed
                # physical inputs are placed against this geometry (kernels/capture/image/boot_memory.py's
                # q35_ram_top), so a guest whose layout moved would be checked against the wrong top.
                "q35,accel=kvm,memory-backend=eval-ram,max-ram-below-4g=2G",
                "-cpu",
                "host,host-phys-bits=on",
                "-global",
                "q35-pcihost.pci-hole64-size=128G",
                "-smp",
                f"{self.vcpus},sockets=1,cores={self.vcpus},threads=1",
                "-m",
                str(self.memory_mib),
                "-nodefaults",
                "-display",
                "none",
                "-serial",
                "stdio",
                "-no-reboot",
                "-monitor",
                "none",
                "-qmp",
                f"unix:{qmp},server=on,wait=off",
                "-netdev",
                f"tap,id=eval-net,ifname={self.tap},script=no,downscript=no,vhost=on",
                "-device",
                "virtio-net-pci,netdev=eval-net",
                *io_threads(IO_THREADS, "eval-disk"),
                "-drive",
                f"if=none,id=eval-disk,format=raw,cache=none,aio=io_uring,readonly=on,file={self.disk}",
                "-device",
                disk_device("virtio-blk-pci", "eval-disk", "eval-disk", IO_THREADS, 4),
                "-drive",
                f"if=pflash,format=raw,unit=0,file={FIRMWARE}/OVMF_CODE_4M.fd,readonly=on",
                "-drive",
                f"if=pflash,format=raw,unit=1,file={self.run_dir}/eval-vars.fd",
                *self.payload,
            ]
            if self.disk is None:
                start = self.command.index("iothread,id=eval-disk0") - 1
                end = self.command.index(
                    disk_device("virtio-blk-pci", "eval-disk", "eval-disk", IO_THREADS, 4))
                del self.command[start:end + 1]
            if self.nvme and self.disk:
                i = self.command.index(
                    disk_device("virtio-blk-pci", "eval-disk", "eval-disk", IO_THREADS, 4)
                )
                # NVMe takes neither an iothread nor a vq mapping in this
                # QEMU; the metadata disk is read once per boot, not the
                # model path, so the model disks keep the threads.
                self.command[i] = "nvme,drive=eval-disk,serial=modelos-image,bootindex=1"
                # The four iothreads this device no longer uses, removed by
                # value so no neighbour is clipped.
                for index in range(IO_THREADS):
                    at = self.command.index("-object", 0)
                    while not self.command[at + 1].startswith("iothread,id=eval-disk"):
                        at = self.command.index("-object", at + 1)
                    del self.command[at:at + 2]
            if isinstance(self.nvme, str):
                # An already assigned controller replaces the emulated System
                # disk in the same PCI order. Its namespace 1 holds that Image.
                self.command += ["-device", "vfio-pci,host=" + self.nvme + ",bootindex=1"]
                self.record["physical_nvme"] = self.nvme
            if self.firmware_disk:
                self.record.update(boot="UEFI NVMe ESP", firmware_disk=str(self.firmware_disk))
            if not self.cpu_only:
                for device in self.gpu_devices if self.gpu else ():
                    self.command += ["-device", "vfio-pci,host=" + device]
            # Additional readonly inputs follow the frozen GPU devices, so
            # a checkpoint volume cannot move the captured GPU PCI address.
            for index,disk in enumerate(self.data_disks):
                identifier="eval-data-"+str(index)
                self.command += [*io_threads(IO_THREADS, identifier),
                    "-drive",f"if=none,id={identifier},format=raw,cache=none,aio=io_uring,readonly=on,file={disk}",
                    "-device",disk_device("virtio-blk-pci", identifier, identifier, IO_THREADS, 4)]
            # A writable disk is exported without `readonly=on` and with a cache mode, so the guest can
            # write it; it is a copy (see `local_timing_copy`), so the input inode is never touched.
            for index,disk in enumerate(self.writable_disks):
                identifier="eval-cache-"+str(index)
                # Cache media is uncached like the models: the host page
                # cache would otherwise absorb a store and the device would
                # not see the line the operator asked it to be measured at.
                self.command += [*io_threads(IO_THREADS, identifier),
                    "-drive",f"if=none,id={identifier},format=raw,cache=none,aio=io_uring,file={disk}",
                    "-device",disk_device("virtio-blk-pci", identifier, identifier, IO_THREADS, 4)]
            # Preserve the captured GPU BDF. An extra metadata adapter must
            # follow the frozen VFIO devices rather than consume their slot.
            if self.firmware_disk and self.firmware_disk != self.disk:
                self.command += [
                    "-drive",
                    f"if=none,id=efi-boot,format=raw,readonly=on,file={self.firmware_disk}",
                    "-device",
                    "nvme,drive=efi-boot,serial=modelos-efi,bootindex=1",
                ]
            # Opt in only for a trusted private guest. Append after the frozen PCI slots.
            if os.environ.get("MODELOS_WARM") == "1":
                from eval.replace import attach, session
                if isinstance(self.nvme, str):
                    raise ValueError("warm replacement requires emulated system NVMe")
                from eval.checkpoint import provision, unsupported
                refusal = unsupported(self.command)
                if not refusal:
                    self.warm_overlays = provision(self.command, self.run_dir)
                self.warm_monitor = tempfile.TemporaryDirectory(prefix="modelos-warm-")
                monitor = Path(self.warm_monitor.name) / "control"
                self.command += ["-qmp", f"unix:{monitor},server=on,wait=off", *attach(self.run_dir / "warm.bin")]
                if self.gpu:
                    from eval.replace import trace_args
                    self.command += trace_args(self.run_dir / "warm.trace")
                    self.record["warm_gpu_devices"] = self.gpu_devices
                self.record["warm_device"] = str(self.run_dir / "warm.bin")
            if self.cpu_only:
                self.record.update(gpu_passthrough=False, gpu_lock=False, firmware="OVMF UEFI")
            # Preboot only: the parent/lock owner keeps running. No active GPU process
            # is suspended. CPUs are released immediately after their initial pinning.
            self.command += ["-S"]
            # Host workers have an inherited virtual-address-space ceiling.
            # QEMU needs large PCI apertures; its actual RSS remains charged
            # to the job cgroup/watchdog and the host-wide guest admission.
            bounded = bool(os.environ.get("MODELOS_JOB_HOST_LIMIT"))
            prefix = ["prlimit", "--as=unlimited", "--"] if bounded else []
            execution = ["setpriv", "--pdeathsig", "KILL", "taskset", "-c", "20-23", *prefix, *self.command]
            self.record.update(
                command=execution,
                qemu_argv=self.command,
                tap=self.tap,
                loadavg=Path("/proc/loadavg").read_text().strip(),
            )
            self.save()
            self.log = (self.run_dir / "eval-boot.log").open("wb")
            self.record["qemu_start_monotonic_ns"] = time.monotonic_ns()
            self.process = subprocess.Popen(
                execution,
                stdin=subprocess.DEVNULL,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                pass_fds=(*self.memory_guard.fds, *gpu_fds),
            )
            deadline = time.monotonic() + 20
            while not qmp.exists():
                if self.process.poll() is not None:
                    raise SetupError("QEMU exited before QMP; see eval-boot.log")
                if time.monotonic() > deadline:
                    raise SetupError("QMP initialization timed out")
                time.sleep(0.01)
            socket_ready = time.monotonic_ns()
            self.qmp_socket = socket.socket(socket.AF_UNIX)
            self.qmp_socket.settimeout(180)
            self.qmp_socket.connect(str(qmp))
            self.qmp_file = self.qmp_socket.makefile("rwb", buffering=0)
            json.loads(self.qmp_file.readline())
            greeted = time.monotonic_ns()
            before_capabilities=self.process_counters()
            self.qmp("qmp_capabilities")
            capabilities_ready = time.monotonic_ns()
            after_capabilities=self.process_counters()
            # QMP greets early, but capabilities wait until immutable loader payloads
            # have been read. This is startup only; the guest has not executed yet.
            self.qmp_socket.settimeout(10)
            if "warm_device" in self.record:
                from eval.checkpoint import blocked
                refusal = refusal or blocked(self.qmp)
                if refusal:
                    self.record["warm_checkpoint"] = "unavailable: " + refusal
                session(self.run_dir / "warm.bin", json.loads((paths["build"] / "build-done.json").read_text()),
                        [self.disk, self.firmware_disk, *self.data_disks], monitor,
                        self.run_dir / "eval-boot.log", refusal)
            cpus = self.qmp("query-cpus-fast")
            if len(cpus) != self.vcpus:
                raise SetupError("QEMU did not create the required vCPU count")
            for cpu in cpus:
                index = cpu["cpu-index"]
                tid = cpu["thread-id"]
                self.cpu_tids.add(tid)
                self.pin(tid, {self.record["vcpu_host_cpus"][index]})
                self.record["vcpus"].append(
                    dict(index=index, tid=tid, cpus=sorted(os.sched_getaffinity(tid)))
                )
            self.host_threads()
            self.record["guest_resume_monotonic_ns"] = time.monotonic_ns()
            self.record["qemu_initialization"] = dict(
                socket_wait_ns=socket_ready-self.record["qemu_start_monotonic_ns"],
                greeting_wait_ns=greeted-socket_ready,
                capabilities_wait_ns=capabilities_ready-greeted,
                before_capabilities=before_capabilities,
                after_capabilities=after_capabilities,
                thread_pinning_ns=self.record["guest_resume_monotonic_ns"]-capabilities_ready,
            )
            self.qmp("cont")
            self.record["pinned_before_boot"] = True
            self.save()
            self.watcher = threading.Thread(target=self.monitor, daemon=True)
            self.watcher.start()
            if threading.current_thread() is threading.main_thread():

                def interrupted(signum, frame):
                    old = self.signal_handlers.get(signum)
                    try:
                        self.record['termination_registers'] = self.qmp('human-monitor-command', {'command-line': 'info registers -a'})
                    except Exception as error:
                        self.record['termination_registers'] = dict(error=repr(error))
                    try:
                        from eval.observe_failure import gpu_bar0
                        bar = gpu_bar0(self.qmp('query-pci'))
                        self.record['termination_mmu'] = {hex(offset): self.qmp('human-monitor-command',
                            {'command-line': f'xp /{count}wx {bar + offset:#x}'})
                            for offset, count in ((0xb83000, 5), (0xb83020, 5), (0xb83080, 6))}
                    except Exception as error:
                        self.record['termination_mmu'] = dict(error=repr(error))
                    self.save()
                    self.close()
                    if callable(old):
                        old(signum, frame)
                    raise SystemExit(128 + signum)

                for number in (signal.SIGINT, signal.SIGTERM):
                    self.signal_handlers[number] = signal.getsignal(number)
                    signal.signal(number, interrupted)
            self.fault_watch = GuestFaultWatch(self.run_dir / "eval-boot.log",
                self.run_dir / "warm.json" if "warm_device" in self.record else None).start()
            return self
        except BaseException as e:
            self.record["error"] = repr(e)
            self.close()
            raise

    @contextlib.contextmanager
    def client_affinity(self):
        with client_affinity():
            yield

    def verify(self):
        """Call after guest NIC readiness, before measuring a request."""
        with self.mutex:
            self.host_threads()
            if self.record.get("affinity_error"):
                raise SetupError(self.record["affinity_error"])
            if not self.record["vhost_threads"]:
                raise SetupError(
                    "No vhost worker visible in the Workspace /proc; need host PID visibility to verify/pin it"
                )
            for row in self.record["vcpus"]:
                if os.sched_getaffinity(row["tid"]) != {self.record["vcpu_host_cpus"][row["index"]]}:
                    raise SetupError("vCPU affinity changed during boot")
            self.record["vhost_verified"] = True
            self.save()

    def poll(self):
        return self.process.poll()

    def wait(self, timeout=None):
        code = self.process.wait(timeout=timeout)
        self.close()
        return code

    def terminate(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def kill(self):
        if self.process and self.process.poll() is None:
            self.process.kill()

    def stop_fault_watch(self):
        if self.fault_watch is not None:
            self.fault_watch.close()
            self.fault_watch = None

    def close(self):
        self.stop_fault_watch()
        if self.closed:
            return
        self.closed = True
        self.stop.set()
        if threading.current_thread() is threading.main_thread():
            for number, handler in self.signal_handlers.items():
                signal.signal(number, handler)
        if self.watcher:
            self.watcher.join(timeout=2)
        for tid, mask in self.original.items():
            try:
                os.sched_setaffinity(tid, mask)
            except (ProcessLookupError, FileNotFoundError):
                pass
        if self.process and self.process.poll() is None:
            try:
                self.qmp("quit")
            except (OSError, ValueError, SetupError):
                self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=15)
        # Writes are raw evidence, not disposable input mirrors. Retain the
        # actual post-QEMU volume in this job before any input cleanup.
        for index,path in enumerate(self.writable_disks):
            output=self.run_dir/("cache-output-%d.raw"%index)
            overlay = self.warm_overlays.get(Path(path).resolve())
            if overlay:
                subprocess.run(["qemu-img", "convert", "-O", "raw", overlay, output], check=True)
            else:
                subprocess.run(["cp","--reflink=auto","--sparse=always",str(path),str(output)],check=True)
            self.record["cache_devices"][index]["output"]=str(output)
        for f in [self.qmp_file, self.qmp_socket, self.log]:
            if f:
                f.close()
        if self.warm_monitor is not None:
            self.warm_monitor.cleanup()
            self.warm_monitor = None
        if self.qmp_directory is not None:
            self.qmp_directory.cleanup()
            self.qmp_directory = None
        removed = True
        if self.tap_created:
            deletion = subprocess.run(
                ["ip", "link", "del", self.tap], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
            removed = deletion.returncode == 0
            if not removed:
                self.record["tap_cleanup_error"] = deletion.stderr.decode(errors="replace")
        self.record.update(end_ns=time.time_ns(), affinities_restored=True, tap_removed=removed)
        try:
            if self.gpu:
                self.record["vendor_after"] = hex(vendor(self.gpu_devices[0]))
            if self.record.get("vendor_after") == "0xffff":
                STOP.write_text("Evaluation launcher: GPU vendor 0xffff after VM teardown\n")
        except OSError as e:
            self.record["vendor_error"] = repr(e)
        self.save()
        if self.memory_guard:
            self.memory_guard.release()
            self.memory_guard = None
        if self.guard:
            self.guard.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def launch(
    command,
    run_dir,
    profile="small",
    timing_disk=None,
    gpu=True,
    guest_host=None,
    tap_host=None,
    role_memory_mib=None,
    no_disk=False,
    firmware_disk=None,
    nvme=False,
    recovery_health=False,
    data_disks=(),
    writable_disks=(),
):
    return Guest(
        command,
        run_dir,
        profile,
        timing_disk,
        gpu,
        guest_host,
        tap_host,
        role_memory_mib,
        no_disk=no_disk,
        firmware_disk=firmware_disk,
        nvme=nvme,
        recovery_health=recovery_health,
        data_disks=data_disks,
        writable_disks=writable_disks,
    ).start()
