#!/usr/bin/env python3
"""Serve a prepared ModelOS boot Image through the existing VM launcher."""
import argparse
import asyncio
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paths import paths, build_locks
from tools.watchdog import fetch, recovery_command, stop_group, termination_signals


async def forward(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def wait_ready(vm, url, timeout, log, expected_models=1):
    deadline = time.monotonic() + timeout
    while vm.poll() is None:
        ready = await asyncio.to_thread(fetch, url, 0.5)
        if vm.poll() is not None:
            break
        if ready['status'] == 200:
            # /readyz turns 200 once any model is ready; wait for the others too.
            metrics = await asyncio.to_thread(fetch, url.replace('/readyz', '/metrics'), 0.5)
            if vm.poll() is not None:
                break
            count = {state: sum(int(n) for n in re.findall(rf'state="{state}"\}} (\d+)', metrics.get('body', '')))
                     for state in ('ready', 'activating', 'unloaded', 'restoring', 'failed')}
            if metrics['status'] == 200 and not metrics['truncated'] and not (
                    count['activating'] or count['unloaded'] or count['restoring']):
                if count['ready'] >= expected_models:
                    return
                if count['failed'] and count['ready'] + count['failed'] >= expected_models:
                    raise RuntimeError(f"{count['failed']} of {expected_models} models failed to activate; see {log}")
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Model readiness timeout; see {log}')
        await asyncio.sleep(0.5)
    code = vm.poll()
    try:
        with log.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 4096))
            tail = stream.read(4096).decode('utf-8', errors='replace')
    except OSError as error:
        tail = f'Log unavailable: {error}'
    raise RuntimeError(f'VM exited before readiness (return code {code}); see {log}\n{tail}')


def preflight():
    if not shutil.which('qemu-system-x86_64'):
        raise RuntimeError('qemu-system-x86_64 is not on PATH; install QEMU or add it to PATH')
    if not os.access('/dev/kvm', os.R_OK | os.W_OK):
        raise RuntimeError('/dev/kvm is missing or not accessible; enable KVM and grant this user access')


async def drain(server, connections, timeout):
    """Stop accepting, give open connections `timeout` seconds to finish, then cancel the rest."""
    server.close()
    _, pending = await asyncio.wait(tuple(connections), timeout=timeout) if connections else (None, ())
    for connection in pending:
        connection.cancel()
    await asyncio.gather(*connections, return_exceptions=True)


async def serve(args, settings, directory):
    from eval.guest import launch
    connections = set()
    async def relay(reader, writer):
        connections.add(asyncio.current_task())
        peer = None
        pumps = []
        try:
            async with asyncio.timeout(5):
                upstream, peer = await asyncio.open_connection('10.0.2.15', 8000)
            pumps = [asyncio.create_task(forward(reader, peer)), asyncio.create_task(forward(upstream, writer))]
            await asyncio.gather(*pumps)
        except OSError:
            if peer is None:
                body = b'{"error":{"message":"Guest connection failed","type":"server_error","param":null,"code":"model_unavailable"}}'
                writer.write(f'HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\nConnection: close\r\nContent-Length: {len(body)}\r\n\r\n'.encode() + body)
                try:
                    await writer.drain()
                    writer.write_eof()
                    async with asyncio.timeout(1):
                        while await reader.read(65536):
                            pass
                except (OSError, TimeoutError):
                    pass
        finally:
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
            writer.close()
            if peer:
                peer.close()
            connections.discard(asyncio.current_task())

    # Bind before reserving the GPU, so a port conflict cannot boot a guest.
    async with await asyncio.start_server(relay, args.host, args.port, start_serving=False) as server:
        from eval.live import serving
        lease = (serving(paths['build'], Path(settings['disk']).parent)
                 if os.environ.get("MODELOS_WARM") == "1" else build_locks(paths['build']))
        with lease, launch(['qemu-system-x86_64'], directory / 'guest',
                    timing_disk=settings['disk'], firmware_disk=settings['disk'], nvme=True,
                    profile=args.profile, role_memory_mib=settings.get('required_memory_mib'),
                    data_disks=[row['path'] for row in settings.get('model_disks', [])]) as vm:
            watchdog = None
            stopping = asyncio.Event()
            received = []
            loop = asyncio.get_running_loop()
            try:
                await wait_ready(vm, 'http://10.0.2.15:8000/readyz', args.startup_timeout,
                                 directory / 'guest/eval-boot.log', settings['expected_models'])
                for number in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(number, lambda number=number: (received.append(number), stopping.set()))
                await server.start_serving()
                if args.watchdog:
                    with (directory / 'watchdog.jsonl').open('x') as log:
                        watchdog = subprocess.Popen(settings['watchdog_argv'], stdout=log, stderr=log, start_new_session=True)
                print(json.dumps(dict(url=settings['url'], evidence=str(directory), status='ready',
                    endpoints={path: settings['url'] + path for path in
                               ('/v1/models', '/v1/chat/completions', '/v1/completions', '/healthz', '/readyz', '/metrics')})), flush=True)
                while vm.poll() is None and not stopping.is_set():
                    if watchdog and watchdog.poll() is not None:
                        raise RuntimeError(f'Watchdog exited; see {directory / "watchdog.jsonl"}')
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stopping.wait(), 0.5)
                if received:
                    await drain(server, connections, args.shutdown_timeout)
                    return 128 + received[0]
                code = vm.poll()
                print(json.dumps(dict(status='stopped', returncode=code, evidence=str(directory))), flush=True)
                return code
            finally:
                await drain(server, connections, 0)
                if watchdog:
                    stop_group(watchdog, timeout=5)


@termination_signals()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=paths['build'] / 'build-done.json',
                        help='Boot receipt with disk/model_disks/memory, or a raw UEFI boot disk')
    parser.add_argument('--model-disk', type=Path, action='append', help='Attached model disks in device order; overrides receipt')
    parser.add_argument('--memory-mib', type=int, help='Guest RAM; defaults to receipt, otherwise 32768 MiB')
    parser.add_argument('--profile', choices=['small', 'offload'], default='small')
    parser.add_argument('--startup-timeout', type=float, default=180, help='Seconds to wait for /readyz before watchdog starts')
    parser.add_argument('--shutdown-timeout', type=float, default=15.0, help='Seconds to let open connections finish after SIGTERM/SIGINT')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--watchdog', action='store_true', help='Retain health incidents with tools/watchdog.py')
    parser.add_argument('--restart-command', help='Explicit watchdog recovery command, parsed without a shell')
    parser.add_argument('--evidence-root', type=Path, default=paths['jobs'])
    parser.add_argument('--dry-run', action='store_true', help='Print the launch plan without creating files or launching a VM')
    args = parser.parse_args()
    if os.environ.get("MODELOS_WARM") == "1" and (
            args.image.resolve() != (paths['build'] / 'build-done.json').resolve() or args.model_disk is not None):
        parser.error("warm replacement requires the canonical boot receipt and its original model disks")
    if not 1 <= args.port <= 65535 or (args.memory_mib is not None and args.memory_mib <= 0) or not all(0 < v < float('inf') for v in (args.startup_timeout, args.shutdown_timeout)):
        parser.error('Port must be 1..65535; memory and timeouts must be positive and finite')
    if args.restart_command and not args.watchdog:
        parser.error('--restart-command requires --watchdog')
    try:
        recovery_command(args.restart_command)
    except ValueError as error:
        parser.error(str(error))
    try:
        record = json.loads(args.image.read_text()) if args.image.suffix == '.json' else dict(disk=str(args.image.resolve()))
        if not isinstance(record, dict):
            raise ValueError('Image receipt must be a JSON object')
        if record.get('pass_') is False:
            raise ValueError('Image build did not finish')
        if not isinstance(record.get('disk'), str):
            raise ValueError('Image receipt names no boot disk; assemble it with --boot-disk or pass the boot disk as --image')
        base = args.image.resolve().parent
        settings = dict(disk=str((base / record['disk']).resolve()))
        if args.model_disk is not None:
            settings['model_disks'] = [dict(path=str(p.resolve())) for p in args.model_disk]
        else:
            settings['model_disks'] = [dict(path=str((base / row['path']).resolve())) for row in record.get('model_disks', [])]
        for disk in [settings['disk'], *(row['path'] for row in settings['model_disks'])]:
            if not Path(disk).is_file():
                raise ValueError(f'Disk does not exist: {disk}')
        models = 0 if args.model_disk is not None else len(record.get('models', [])) + len(record.get('graphs', []))
        names = [Path(row['path']).name for row in settings['model_disks']]
        settings['expected_models'] = models or max(1 if names else 0, sum(name != 'flash-parts.raw' for name in names))
        settings['required_memory_mib'] = args.memory_mib or record.get('requested_memory_mib') or record.get('required_memory_mib')
        if settings['required_memory_mib'] is not None and (type(settings['required_memory_mib']) is not int or settings['required_memory_mib'] <= 0):
            raise ValueError('Receipt memory must be a positive integer in MiB')
        url_host = {'0.0.0.0': '127.0.0.1', '::': '::1'}.get(args.host, args.host)
        if ':' in url_host:
            url_host = '[' + url_host.strip('[]') + ']'
        settings['url'] = f'http://{url_host}:{args.port}'
        directory = args.evidence_root / ('serve-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
        settings['watchdog_argv'] = [sys.executable, str(ROOT / 'tools/watchdog.py'), settings['url'], '--evidence-root', str(directory)]
        if args.restart_command:
            settings['watchdog_argv'] += ['--restart-command', args.restart_command]
        if args.dry_run:
            print(json.dumps(dict(settings, dry_run=True, profile=args.profile, evidence=str(directory)), indent=2))
            return 0
        preflight()
        directory.mkdir(parents=True)
        (directory / 'launch.json').write_text(json.dumps(settings, indent=2) + '\n')
        return asyncio.run(serve(args, settings, directory))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps(dict(error=f'Missing receipt field: {error.args[0]}' if isinstance(error, KeyError) else str(error))), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
