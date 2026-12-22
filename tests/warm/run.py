#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run a single CPU-only KVM guest through twenty real image transitions.

The MB1 shim supplies the low boot page. The host publishes through ivshmem.
Pass --head for the Linux role entry, BSP initialization and two APs.
The production allocator, handoff, TSC, ELF loader and CR3 switch come from
modelos-core. The guest omits serving, GPU and inference code.
"""
import argparse
from pathlib import Path
import json
import mmap
import os
import struct
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.paths import paths
from eval import replace, checkpoint

TARGET = "x86_64-unknown-none"
REPORT = struct.Struct("<6Q")
FLAGS = ["-Crelocation-model=static", "-Ccode-model=kernel", "-Cno-redzone=yes",
         "-Cforce-unwind-tables=no", "-Cpanic=abort"]


def build(directory, head, linker, protect=False):
    def run(*args):
        subprocess.run(args, cwd=directory, check=True)

    subprocess.run(["cargo", "build", "--release", "--target", TARGET, "--manifest-path",
                    "os/Cargo.toml", "--features", "kernel"], cwd=ROOT, check=True,
                   env=dict(os.environ, RUSTFLAGS=" ".join(FLAGS)))
    cargo = paths["build"] / "cargo" / TARGET / "release"
    run("as", "--64", head.resolve() if head else HERE / "entry.S", "-o", "entry.o")
    run("as", "--64", HERE / "probe.S", "-o", "probe.o")
    for output, variant in [("guest.elf", [])] + ([("split.elf", ["--cfg", "split_cache"])] if protect else []):
        subprocess.run(["rustc", "--edition=2021", "--crate-type=staticlib", "--target", TARGET,
            "-O", *FLAGS, *variant, *(["--cfg", "checkpoint"] if protect else []), *(["--cfg", "role_head"] if head else []),
            "--extern", f"modelos_core={cargo}/libmodelos_core.rlib",
            "-L", f"dependency={cargo}/deps", HERE / "guest.rs", "-o", directory / "guest.a"], cwd=ROOT, check=True)
        run("ld.lld", "--gc-sections", "-T", linker.resolve() if linker else HERE / "link.lds",
            "-o", output, "entry.o", "probe.o", "guest.a")
    # The role linker may use a different physical load address from the shim.
    symbols = subprocess.check_output(["nm", "--defined-only", "guest.elf"], cwd=directory, text=True)
    bounds = {name: int(value, 16) - 0xffffffff80000000
              for value, _, name in (line.split() for line in symbols.splitlines()
                                     if line.endswith((" startup_64", " _end")))}
    physical = bounds["startup_64"]
    if not 0x200000 <= physical < bounds["_end"] <= 0x4000000 or physical % 0x200000:
        raise RuntimeError("cold image must be 2 MiB aligned and fit in reserved RAM")
    run("as", "--32", "--defsym", f"ENTRY_PA={physical}", HERE / "start.S", "-o", "start.o")
    run("ld", "-m", "elf_i386", "-Ttext=0x100000", "-o", "start", "start.o")


def probe_owner(directory, device, generation):
    with checkpoint.monitor(directory / "control", device, 10) as call:
        info = call("human-monitor-command", **{"command-line": "info usernet"})
        port, = [int(row.split()[3]) for row in info.splitlines() if "TCP[HOST_FORWARD]" in row]
    with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
        if conn.recv(1) != bytes([generation]):
            raise RuntimeError("TCP response from wrong image")
    print(json.dumps({"tcp_generation": generation}), flush=True)


def run_guest(directory, cpus, protect=False):
    device = directory / "mailbox"
    with (directory / "system.raw").open("wb") as disk:
        for marker in range(1, 22):
            disk.write(bytes([marker]) * 4096)
        disk.truncate(16 << 20)
    with (directory / "cache.raw").open("wb") as disk:
        disk.truncate(16 << 20)
    command = ["qemu-system-x86_64", "-accel", "kvm", "-cpu", "host", "-m", "256M",
               "-smp", str(cpus), "-nodefaults", "-no-reboot", "-display", "none",
               "-kernel", "start", *replace.attach(device, checkpoint=protect), *replace.trace_args(directory / "warm.trace"), "-device", "loader,file=guest.elf",
               "-device", "isa-debug-exit,iobase=0xf4,iosize=4", "-debugcon", "stdio",
               "-drive", "if=none,id=system,file=system.raw,format=raw,readonly=on,throttling.iops-read=100",
               "-device", "nvme,drive=system,serial=warm-test",
               "-drive", f"if=none,id=cache,file={directory}/cache.raw,format=raw",
               "-device", "virtio-blk-pci,drive=cache,disable-legacy=on",
               "-device", "virtio-net-pci,disable-legacy=on",
               "-serial", "file:serial.log"]
    if protect:
        command[command.index("virtio-net-pci,disable-legacy=on")] += ",netdev=peer"
        command += ["-netdev", "user,id=peer,restrict=on,hostfwd=tcp:127.0.0.1:0-:8000"]
        checkpoint.provision(command, directory)
        command += ["-qmp", "unix:control,server=on,wait=off"]
    print(json.dumps({"command": command}), flush=True)
    rows = []
    images = [(directory / "guest.elf").read_bytes()]
    if protect:
        images.append((directory / "split.elf").read_bytes())

    def candidate(number):
        image = bytearray(images[number % len(images)])
        marker = struct.pack("<Q", 0x475452414e530000)
        if image.count(marker) != 1:
            raise RuntimeError("cannot locate the test image generation instruction")
        struct.pack_into("<H", image, image.index(marker), number)
        return image

    # The test owner maps the transport. Separate CLI processes take its
    # advisory lock for recovery and commit, with no concurrent publisher.
    with device.open("r+b") as backing, mmap.mmap(backing.fileno(), 0) as mailbox, subprocess.Popen(
            command, cwd=directory, stdout=subprocess.PIPE) as guest:
        try:
            import selectors
            with selectors.DefaultSelector() as selector:
                selector.register(guest.stdout, selectors.EVENT_READ)
                deadline = time.monotonic() + (90 if protect else 30)
                data = b""
                restored = set()
                receipt = device.with_suffix(".json")
                if protect:
                    checkpoint.store(receipt, dict(generation=0, monitor=str(directory / "control")))
                while len(rows) < 21 and selector.select(max(0, deadline - time.monotonic())):
                    chunk = os.read(guest.stdout.fileno(), REPORT.size - len(data))
                    if not chunk:
                        break
                    data += chunk
                    if len(data) == REPORT.size:
                        generation, address, page, hz, ticks, online = REPORT.unpack(data)
                        if online != cpus:
                            raise RuntimeError(f"generation {generation} has {online}/{cpus} cores")
                        row = dict(generation=generation, address=address, page=page, hz=hz,
                                   guest_ns=ticks, host_ns=time.monotonic_ns(), cpus=online)
                        status = replace.status(mailbox)
                        row["guest_stage_ns"] = status["guest_stage_ns"]
                        if generation and not row["guest_stage_ns"]:
                            raise RuntimeError(f"missing or reversed guest clock sample: {status}")
                        print(json.dumps(row), flush=True)
                        rows.append(row)
                        if status["generation"] != generation:
                            raise RuntimeError("wrong generation in shared device")
                        if protect:
                            probe_owner(directory, device, generation)
                        if protect and generation == 0:
                            # KVM takes a restored TSC within one second of the reset
                            # value for vCPU synchronization and drops it.
                            time.sleep(1.5)
                            # Kill the publisher without closing the transaction.
                            child = os.fork()
                            if child == 0:
                                try:
                                    with checkpoint.monitor(directory / "control", device, 10) as call:
                                        point = checkpoint.Checkpoint(call, receipt, lambda: replace.status(mailbox))
                                        point.begin(json.loads(receipt.read_text()))
                                        replace.publish(mailbox, candidate(1), 0, False)
                                        os._exit(61)
                                except BaseException as error:
                                    print(f"publisher stopped: {error}", flush=True)
                                    os._exit(2)
                            if os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) != 61:
                                raise RuntimeError("publisher did not reach its crash point")
                            data = b""
                            continue
                        if protect:
                            current = json.loads(receipt.read_text())
                            rollback = generation in (1, 2) and generation not in restored
                            if not rollback or generation == 2:
                                with checkpoint.monitor(directory / "control", device, 10) as call:
                                    point = checkpoint.Checkpoint(call, receipt, lambda: replace.status(mailbox))
                                    point.accept(current, generation=generation)
                                current = json.loads(receipt.read_text())
                            subprocess.run([sys.executable, "-m", "eval.replace", device,
                                            "--generation", str(current["generation"]),
                                            "--rollback" if rollback else "--commit"],
                                           cwd=ROOT, check=True, timeout=15, stdout=subprocess.PIPE)
                            if rollback:
                                rows.pop()
                                restored.add(generation)
                                generation -= 1
                                probe_owner(directory, device, generation)
                                print(json.dumps({"restored": replace.status(mailbox),
                                                  "phase": current["undo"]["phase"]}), flush=True)
                            with checkpoint.monitor(directory / "control", device, 10) as call:
                                if generation < 20:
                                    point = checkpoint.Checkpoint(call, receipt, lambda: replace.status(mailbox))
                                    point.begin(json.loads(receipt.read_text()))
                                else:
                                    call('quit')
                        if not protect and generation == 0:
                            replace.publish(mailbox, b"bad ELF", 0, False)
                            while replace.status(mailbox)["state"] != replace.REJECTED:
                                if time.monotonic() >= deadline:
                                    raise RuntimeError("malformed candidate was not rejected")
                                time.sleep(.001)
                        if generation < 20:
                            replace.publish(mailbox, candidate(generation + 1), generation, False)
                        data = b""
            result = guest.wait(timeout=2)
        finally:
            if guest.poll() is None:
                guest.kill()
            print((directory / "serial.log").read_text(errors="replace"), file=sys.stderr)
    log = (directory / "serial.log").read_text()
    # 21 cold or warm entries and two retries. A restored owner never starts its disk again.
    if protect and (restored != {1, 2} or log.count("WARM_CACHE_VERIFIED") != 22
                    or log.count("ROLE_NVME_READY") != 23):
        raise RuntimeError("missing resumed device checks")
    if result != (0 if protect else 33) or [r["generation"] for r in rows] != list(range(21)):
        raise RuntimeError(f"unexpected guest exit {result} after {len(rows)} entries")
    for prev, row in zip(rows, rows[1:]):
        if row["hz"] != rows[0]["hz"] or not row["hz"] or row["guest_ns"] <= prev["guest_ns"]:
            raise RuntimeError("clock discontinuity")
        if row["address"] == prev["address"] or row["page"] == prev["page"]:
            raise RuntimeError("image or retained page overwritten in place")
    print(json.dumps({"replacements": 20, "host_elapsed_ns": rows[-1]["host_ns"] - rows[0]["host_ns"],
                      "guest_elapsed_ns": rows[-1]["guest_ns"] - rows[0]["guest_ns"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, help="role head.S from the Linux workspace")
    parser.add_argument("--linker", type=Path, help="role vmlinux.lds.S for --head")
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    if args.linker and not args.head:
        parser.error("--linker requires --head")
    paths["build"].mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths["build"]) as staging:
        build(Path(staging), args.head, args.linker, args.checkpoint)
        run_guest(Path(staging), 3 if args.head else 1, args.checkpoint)
