"""Non-GPU regressions from rev-eng: real parsers, files and subprocess trees."""

import json
import lzma
import os
from pathlib import Path
from tools.paths import receipt_path
from tests.rust_runtime import native_library, os_library
import subprocess
import sys
from contextlib import nullcontext
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from eval import artifacts, boundary, gates, health, job, perf, result, stock
from tests.support.checkpoint import placement_object
from eval.process import client_group
from tests.test_paired import PairedCounters, PairedRecords, PairedSchedule, PairedStatistics  # eval/paired.py


class FrameworkReview(unittest.TestCase):
    def test_pack_image_symlink_loop_retains_failure_receipt(self):
        root_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            loop = root / 'loop'
            loop.symlink_to(loop.name)
            receipt = root / 'verify.json'
            run = subprocess.run([
                sys.executable, str(root_dir / 'tools/pack_image.py'),
                'verify', str(loop), '--receipt', str(receipt)],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(run.returncode, 1, (run.stdout, run.stderr))
            result = json.loads(run.stdout)
            self.assertEqual((run.stderr, result['command'], result['pass_']), ('', 'verify', False))
            self.assertIn(str(loop), result['error'])
            self.assertEqual(json.loads(receipt.read_text()), result)
            absent = subprocess.run([sys.executable, str(root_dir / 'tools/pack_image.py'), 'pack', '--dry-run',
                                     '--weights', 'w', '--programs', 'p', '--numerical', 'n', '--catalog', 'c',
                                     '--output', 'o', '--receipt', str(root / 'none/r.json')], capture_output=True, text=True)
            self.assertIn('Receipt directory does not exist', json.loads(absent.stdout)['error'])

    def test_boot_tape_check_rejects_unfinished_build_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            receipt = Path(temporary) / 'build-done.json'
            receipt.write_text(json.dumps(dict(pass_=False, disk='disk.img')))
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'tools/pack_image.py'),
                                  'boot-tape-check', str(receipt)], capture_output=True, text=True, timeout=10)
            self.assertEqual((run.returncode, json.loads(run.stdout)['error']), (1, 'Image build did not finish'))

    def test_a_corpus_record_with_a_line_separator_in_its_text_stays_one_record(self):
        # JSON leaves U+2028 unescaped inside a string, and str.splitlines()
        # breaks there: nine RQ1 corpora (ShareGPT text) failed to parse.
        with tempfile.TemporaryDirectory() as root:
            corpus = Path(root) / "corpus.jsonl"
            rows = [dict(model_id="", text="a\u2028b"), dict(model_id="m1", text="c\u2029d\x85e")]
            corpus.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            self.assertEqual(perf._copy_model_ids(corpus, 1), ["m1"])

    def test_witness_status_queries_reuse_one_tcp_connection(self):
        import ast
        import http.client
        from urllib.parse import urlsplit
        root=Path(__file__).resolve().parents[1]
        source=(root/"tests/owner.py").read_text()
        witness=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="witness")
        control=next(n for n in ast.walk(witness) if isinstance(n,ast.FunctionDef) and n.name=="control")
        peers=[]
        class Handler(BaseHTTPRequestHandler):
            protocol_version="HTTP/1.1"
            def do_GET(self):
                peers.append(self.client_address)
                body=json.dumps(dict(query=len(peers))).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
            def log_message(self,*args):pass
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            connection=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=5)
            env=dict(connection=connection,address=urlsplit("http://127.0.0.1"),json=json,
                     progress=lambda *a,**kw:None,RemoteDisconnected=http.client.RemoteDisconnected)
            exec(compile(ast.Module(body=[control],type_ignores=[]),"actual witness control","exec"),env)
            try:
                for count in range(1,257):self.assertEqual(env["control"]("/modelos/control/stats","GET")["query"],count)
                self.assertEqual(len(set(peers)),1)
            finally:connection.close();server.shutdown();thread.join()

    def test_lifecycle_control_drains_body_before_large_reply(self):
        from eval.lifecycle import discard_request_body,request
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                discard_request_body(self)
                body=json.dumps(dict(files=["checkpoint-file"]*12000)).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
            def log_message(self,*args):pass
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:self.assertEqual(len(request("http://127.0.0.1:"+str(server.server_port),"/prepare",{})["files"]),12000)
            finally:server.shutdown();thread.join()

    def test_checkpoint_tool_passes_an_owned_log_descriptor(self):
        from eval.lifecycle import CheckpointBackend
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);original=root/"original.log";original.write_bytes(b"captured\n")
            backend=CheckpointBackend(dict(engine="sglang-stock",path="model",port=8000,checkpoint={}),root/"target",root)
            backend.stage=root/"stage";backend.stage.mkdir()
            working=backend.stage/"server.log";working.write_bytes(original.read_bytes())
            with working.open("ab") as output:
                backend.tool([sys.executable,"-c","import os,sys;os.write(int(sys.argv[1]),b'restored\\n')",str(output.fileno())],"inherit",pass_fds=(output.fileno(),))
            self.assertEqual(original.read_bytes(),b"captured\n")
            self.assertEqual(working.read_bytes(),b"captured\nrestored\n")

    def test_custom_backend_environment_overrides_reach_the_child(self):
        from eval.lifecycle import Backend,CheckpointBackend
        import time
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            output=root/"environment.json"
            model=dict(engine="sglang-stock",path="model",port=8000,
                argv=[sys.executable,"-c","import os,json,time;from pathlib import Path;p=Path(os.environ['OUTPUT']+'.tmp');p.write_text(json.dumps(dict(home=os.environ['HOME'],tmp=os.environ['TMPDIR'])));p.replace(os.environ['OUTPUT']);time.sleep(60)"],
                env=dict(HOME="{job}/custom-home",TMPDIR="{job}/custom-tmp",OUTPUT=str(output)))
            backend=Backend(model,root/"target",root)
            try:
                with patch("eval.lifecycle.request",return_value={}):backend.start()
                deadline=time.monotonic()+5
                while not output.exists() and time.monotonic()<deadline:time.sleep(.01)
                self.assertEqual(json.loads(output.read_text()),dict(home=str(root/"custom-home"),tmp=str(root/"custom-tmp")))
            finally:backend.stop()
            restored=CheckpointBackend(dict(model,checkpoint=dict(environment=dict(PATH="custom-bin",LD_LIBRARY_PATH="custom-libs"))),root/"restored",root)
            self.assertEqual(restored.environment["PATH"],"custom-bin")
            self.assertEqual(restored.environment["LD_LIBRARY_PATH"],"custom-libs")

    def test_restored_child_is_owned_and_reaped(self):
        from eval.lifecycle import RestoredProcess
        pid=os.fork()
        if pid==0:os._exit(7)
        child=RestoredProcess(pid)
        self.assertEqual(child.wait(timeout=5),7)
        self.assertEqual(child.poll(),7)
        with self.assertRaises(ChildProcessError):os.waitpid(pid,os.WNOHANG)

    def test_lifecycle_http_failure_keeps_the_controller_reason(self):
        from eval.lifecycle import request
        from urllib.error import HTTPError
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body=b'{"error":"companion OOM"}'
                self.send_response(500);self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
            def log_message(self,*args):pass
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                with self.assertRaisesRegex(HTTPError,"companion OOM"):
                    request("http://127.0.0.1:"+str(server.server_port),"/activate",{})
            finally:server.shutdown();thread.join()

    def test_lifecycle_nvml_uses_the_returned_optional_memory_value(self):
        from eval.lifecycle import Backend
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            backend=Backend(dict(name="model",engine="vllm",port=8000),root/"target",root)
            backend.child=SimpleNamespace(pid=os.getpid())
            values=[SimpleNamespace(pid=os.getpid(),usedGpuMemory=123)]
            nvml=SimpleNamespace(nvmlInit=lambda:None,nvmlShutdown=lambda:None,
                nvmlDeviceGetHandleByIndex=lambda index:0,nvmlDeviceGetComputeRunningProcesses=lambda handle:values)
            with patch.dict(sys.modules,{"pynvml":nvml}):
                measured=backend.resources()
                self.assertEqual(measured["vram_bytes"],123)
                self.assertEqual(measured["cuda_contexts"],[dict(pid=os.getpid(),used_bytes=123)])
                values[0].usedGpuMemory=None
                self.assertIsNone(backend.resources()["vram_bytes"])

    def test_lifecycle_unix_socket_is_independent_of_long_job_root(self):
        from eval.lifecycle import Backend
        import socket
        from uuid import uuid4
        original=tempfile.TemporaryDirectory
        with original() as folder:
            root=Path(folder)
            backend=Backend(dict(engine="vllm",path="model",port=8000),root/("long-job-root-"*12),root)
            def ipc(**kwargs):return original(prefix=kwargs["prefix"],dir=folder)
            with patch("eval.lifecycle.tempfile.TemporaryDirectory",side_effect=ipc),patch("eval.lifecycle.subprocess.Popen") as start,patch("eval.lifecycle.request",return_value={}):
                backend.start()
            env=start.call_args.kwargs["env"]
            self.assertGreater(len(env["TMPDIR"]),107)
            rpc=Path(env["VLLM_RPC_BASE_PATH"])
            with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as connection:
                connection.bind(str(rpc/str(uuid4())))
            with patch("eval.process.stop_group"):backend.stop()
            self.assertFalse(rpc.exists())

    def test_lifecycle_level_two_reloads_after_waking(self):
        from eval.lifecycle import Backend
        with tempfile.TemporaryDirectory() as folder:
            backend=Backend(dict(engine="vllm",port=8000),Path(folder)/"target",Path(folder))
            calls=[]
            with patch("eval.lifecycle.control",side_effect=lambda base,path:calls.append(path)),patch("eval.lifecycle.request",side_effect=lambda base,path,body:calls.append((path,body))):
                backend.activate(2)
            self.assertEqual(calls,["/wake_up",("/collective_rpc",dict(method="reload_weights"))])
            calls=[]
            with patch("eval.lifecycle.control",side_effect=lambda base,path:calls.append(path)):
                backend.activate(1)
            self.assertEqual(calls,["/wake_up"])

    def test_local_timing_mirror_refreshes_trees_and_reuses_existing_disk(self):
        from eval import guest
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);workspace=root/'workspace';local=root/'local'
            tree=workspace/'model';tree.mkdir(parents=True)
            nested=tree/'nested';nested.mkdir()
            file=nested/'weights';file.write_bytes(b'first')
            executable=tree/'worker';executable.write_text('worker');executable.chmod(0o755)
            (tree/'alias').symlink_to('nested/weights')
            with patch.dict(guest.paths,workspace=workspace,local_timing=local):
                copied=guest.local_timing_copy(tree)
                self.assertEqual((copied/'alias').read_bytes(),b'first')
                self.assertTrue((copied/'worker').stat().st_mode&0o100)
                # Editing an existing descendant does not change root mtime.
                stamp=tree.stat().st_mtime_ns
                file.write_bytes(b'changed descendant')
                guest.local_timing_copy(tree)
                self.assertEqual(tree.stat().st_mtime_ns,stamp)
                self.assertEqual((copied/'nested/weights').read_bytes(),b'changed descendant')
                executable.unlink()
                guest.local_timing_copy(tree)
                self.assertFalse((copied/'worker').exists())
                disk=workspace/'disk.raw';disk.write_bytes(b'input')
                legacy=local/'inputs'/'__'.join(disk.parts[1:])
                legacy.write_bytes(disk.read_bytes())
                stat=disk.stat();os.utime(legacy,ns=(stat.st_atime_ns,stat.st_mtime_ns))
                mirrored=guest.local_timing_copy(disk)
                self.assertTrue(os.path.samefile(legacy,mirrored))

    def test_cold_residency_is_bounded_by_a_window_under_address_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"sparse.raw"
            with path.open("wb") as stream:stream.truncate((1<<30)+4097)
            script="""import os,resource,sys
from eval.cold import resident
resource.setrlimit(resource.RLIMIT_AS,(256<<20,256<<20))
fd=os.open(sys.argv[1],os.O_RDONLY)
try:
 present,pages=resident(fd,os.fstat(fd).st_size)
 assert pages==(1<<18)+2,(present,pages)
 assert 0<=present<=pages,(present,pages)
finally:os.close(fd)
"""
            run=subprocess.run([sys.executable,"-c",script,str(path)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)

    def test_parked_cost_preserves_other_models_and_counts_real_wake_requests(self):
        from eval.perf import parked_cost
        state='ready';calls=[]
        def control(method,path):
            nonlocal state
            calls.append((method,path))
            if method=='POST':
                state={'/modelos/control/park':'retained','/modelos/control/load':'ready','/modelos/control/unload':'unloaded'}[path]
            ram={'ready':70,'retained':40,'unloaded':10}[state]
            return dict(models=[dict(id='target',state=state),dict(id='other',state='retained',instance=2)],
                bytes=dict(ram=[ram,0,0,0,0],vram=[100,0,0,0,0],disk=[0]*5))
        requested=[]
        def traffic(name,corpus=None):
            # The real `requests(name, corpus)` takes the corpus the wake must complete; the fake records
            # the name and ignores it, so the count assertion below still measures one call per sample.
            self.assertEqual(state,'ready');requested.append((name,corpus))
            return dict(complete=1,mismatch_rate_complete=1.0)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            # A wake is proved against a bounded corpus, so the helper requires one: without it the traffic
            # call would replay the scene's whole trace once per sample. Two cases is all this fake serves.
            corpus=root/'corpus.jsonl'
            corpus.write_text('{"case_id": "c0"}\n{"case_id": "c1"}\n')
            result=parked_cost(control,traffic,'target',5,root,10,str(corpus))
            self.assertEqual(len(result['samples']),5)
            self.assertEqual(len(requested),5)
            # Every wake must carry the scene's own bounded corpus, not the name alone: that is the whole
            # point of the argument, and a fake that ignored it would pass on the old replay-the-scene path.
            self.assertTrue(all(corpus==str(root/'corpus.jsonl') for _,corpus in requested),requested)
            self.assertEqual(result['unloaded']['models'][1]['state'],'retained')
            for row in result['samples']:
                self.assertEqual(row['observed_parked_instances'],2)
                self.assertEqual(row['parked_delta_bytes']['ram'],[30,0,0,0,0])
                self.assertEqual(row['parked_delta_bytes']['vram'],[0]*5)
                self.assertEqual(row['traffic']['mismatch_rate_complete'],1.0)
            self.assertTrue((root/'parking.json').is_file())
            self.assertFalse(any('/other' in path for _,path in calls))

    def test_cold_tree_keeps_each_observation_without_retaining_rows(self):
        from eval.cold import sample_files
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);tree=root/"inputs";tree.mkdir()
            (tree/"one").write_bytes(b"a"*8192)
            (tree/"two").write_bytes(b"b"*4096)
            (tree/"link").symlink_to(tree/"one")
            with patch("eval.guest.local_timing_copy",side_effect=lambda path:path):
                row=sample_files(dict(cold_sample=dict(files=[str(tree)])),[],None,root)
            observations=[json.loads(line) for line in Path(row["receipt"]).read_text().splitlines()]
            self.assertEqual(row["files"],2)
            self.assertEqual(row["pages"],3)
            self.assertEqual({Path(x["path"]).name for x in observations},{"one","two"})
            self.assertEqual(row["resident_after"],sum(x["resident_after"] for x in observations))

    def test_cold_request_precedes_its_reference_and_keeps_mismatches(self):
        from eval.cold import run_client, phases
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            corpus=root/"corpus.jsonl"
            corpus.write_text(json.dumps(dict(case_id="cold",text="prompt",input_ids=list(range(128))))+"\n")
            launcher=root/"launcher.json"
            launcher.write_text(json.dumps(dict(qemu_start_monotonic_ns=10,guest_resume_monotonic_ns=30,qemu_initialization=dict(socket_wait_ns=12,capabilities_wait_ns=8))))
            calls=[]
            def measured(*args,**kwargs):
                calls.append("cold")
                self.assertEqual(kwargs["cache_policy"],"preflushed")
                kwargs["on_first_token"](70)
                return dict(protocol_completed=True,output_texts=["observed"]),[[5]]
            def reference(*args,**kwargs):
                self.assertEqual(calls,["cold"])
                calls.append("reference")
                return dict(output_ids=[6],output_text="reference",reference_boundary="untimed original worker")
            with patch("eval.boundary.measure",side_effect=measured),patch("eval.boundary.original_worker",side_effect=reference):
                result=run_client(root,dict(engine="sglang-stock",corpus=str(corpus)),dict(base="http://guest",served_model="perf",launcher=str(launcher)))
            self.assertTrue(result["pass_"])
            row=result["cold_start"]
            self.assertEqual(row["qemu_to_first_ns"],60)
            self.assertEqual(row["guest_resume_to_first_ns"],40)
            self.assertEqual(row["qemu_initialization_ns"],20)
            self.assertEqual(row["qemu_initialization"]["capabilities_wait_ns"],8)
            self.assertEqual(row["token_mismatch_rate"],1)
            self.assertTrue(row["text_mismatch"])
            self.assertTrue((root/"cold-reference.json").exists())
            spans=phases("ROLE_STARTUP phase=gpu_boot_restore elapsed_ns=50 total_ns=80\nROLE_RESTORE phase=copy elapsed_ns=20 total_ns=40\n")
            self.assertEqual([x["kind"] for x in spans],["STARTUP","RESTORE"])
            self.assertEqual(spans[1]["elapsed_ns"],20)
            spans=phases("ROLE_NATIVE_IMAGE_RESTORE_PASS slot=5 source_bytes=8192 move_ops=1 crc_cpu_ops=1 fenced=1 elapsed_ns=100 read_ns=75 crc_ns=10\n")
            self.assertEqual([(row["phase"],row["elapsed_ns"]) for row in spans],[("restore",100),("read",75),("crc",10)])
            self.assertTrue(all(row["bytes"]==8192 and row["total_ns"] is None for row in spans))

    def test_native_completed_bytes_report_quality_without_veto(self):
        import importlib
        native=importlib.import_module("eval.native")
        manifest=dict(buffers=dict(output=dict(bytes=4)),grid=[1,1,1],
            output_payload=dict(offset=1,bytes=2,guard_byte=165))
        log="M6_NATIVE_STAGE2_BEGIN bytes=4 cubin=test\nM6_NATIVE_BYTES offset=0 hex=00aabb00\nM6_NATIVE_STAGE2_END release=73 expected=73\n"
        with tempfile.TemporaryDirectory() as temporary:
            expected=Path(temporary)/"cuda.bin";expected.write_bytes(bytes.fromhex("aacc"))
            observed=native.compare_bytes(log,manifest,dict(output=str(expected)),
                "M6_NATIVE_STAGE2","M6_NATIVE_BYTES")
            self.assertTrue(observed["pass_"])
            self.assertFalse(observed["guards_exact"])
            self.assertEqual(observed["mismatched_bytes"],1)
            self.assertEqual(observed["mismatch_rate"],0.5)
            with self.assertRaisesRegex(AssertionError,"release is incomplete"):
                native.compare_bytes(log.replace("release=73","release=72"),manifest,
                    dict(output=str(expected)),"M6_NATIVE_STAGE2","M6_NATIVE_BYTES")

    def test_perf_worker_bootstrap_from_foreign_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            script = str(Path(perf.__file__).resolve())
            command = [sys.executable, '-I', '-c',
                       'import runpy,sys; runpy.run_path(sys.argv[1])', script]
            imported = subprocess.run(command, cwd=folder, capture_output=True, text=True)
            self.assertEqual(imported.returncode, 0, imported.stderr)

    def test_profile_layouts_keep_overlaps_and_unmeasured_fields(self):
        from eval.counters import decode, decode_instances

        common = decode(dict(engine_profile=[8, (1 << 2) | (1 << 15)] + list(range(2, 26))))
        self.assertEqual(common['engine']['steps'], 2)
        self.assertEqual(common['engine']['device_ns'], 15)
        self.assertIsNone(common['engine']['compose_ns'])
        phases = decode(dict(engine_profile=[9, (1 << 26) | (1 << 29)] + list(range(2, 32))))
        self.assertEqual(phases['engine']['router_wait_ns'], 26)
        self.assertEqual(phases['engine']['ple_ns'], 29)
        self.assertIsNone(phases['engine']['device_ns'])
        native = decode(dict(engine_profile=[7] + list(range(1, 16))))
        self.assertEqual(native['engine']['compose_ns'], 4)
        self.assertEqual(native['engine']['emit_ns'], 5)
        self.assertIsNone(native['engine']['input_copy_ns'])
        captured = decode(dict(engine_profile=[4] + list(range(1, 16))))
        self.assertEqual(captured['engine']['prefill_device_ns'], 14)
        self.assertEqual(captured['engine']['decode_device_ns'], 15)
        self.assertIsNone(captured['engine']['compose_ns'])

        routes = lambda total, cpu: dict(instance=2, engine_profile=[11, (1 << 50) | (1 << 51)] + [0]*48 + [total, cpu])
        scoped = decode_instances([routes(480, 120)], [routes(61920, 15480)])[0]
        self.assertEqual(scoped['expert_routes']['routed_rows'], 61440)
        self.assertEqual(scoped['expert_routes']['cpu_rows'], 15360)
        self.assertEqual(scoped['expert_routes']['resident_gpu_fraction'], .75)
        self.assertIsNone(scoped['counters']['text_handoff'])
        self.assertIsNone(common['engine']['routed_expert_rows_total'])
        self.assertIsNone(decode_instances([], [routes(10, 2)])[0]['expert_routes']['routed_rows'])

    def test_perf_pair_retains_paths_and_uses_disjoint_regression_rule(self):
        from eval.compare import pair

        entry = subprocess.run([sys.executable, str(Path(__file__).parents[1] / 'modelos'),
                                'perf', '--help'], capture_output=True, text=True)
        self.assertEqual(entry.returncode, 0, entry.stderr)
        self.assertIn('--compare', entry.stdout)
        a = dict(shape='128/128', batch=1, median_ms=100, min_ms=90, max_ms=110)
        b = dict(a, median_ms=105, min_ms=104, max_ms=112)
        row = pair(dict(closed=[a]), dict(closed=[b]))[0]
        self.assertAlmostEqual(row['b_vs_a_percent'], 5)
        self.assertFalse(row['regression'])
        self.assertIsNone(pair(dict(closed=[a, a]), dict(closed=[b]))[0]['b_vs_a_percent'])

    def test_backbone_readback_joins_disjoint_fenced_layer_extents(self):
        from tools.training.backbone import collect
        from types import SimpleNamespace
        import shlex
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);compiled=root/'compiled';compiled.mkdir()
            first=b"\x80\x3f\x00\x40";second=b"\x40\x40\x80\x40"
            for name in ['backbone-reference.bf16','backbone-cuda.bf16']:(compiled/name).write_bytes(first+second)
            for folder,name in [(compiled,'native-upstream.bf16'),(root,'training-final-norm-gradient.bf16')]:
                (folder/name).write_bytes(first)
            (compiled/'backbone.json').write_text(json.dumps(dict(output_bytes=8,layers=[1,0],logical_parameter_elements=4,
                comparison=dict(tolerance=dict(absolute=0.0,relative=0.0)),producer_commit='fixture')))
            memory={0x100000:first,0x200000:second};calls=[]
            def qmp(command,argument):
                fields=shlex.split(argument['command-line']);calls.append(fields)
                Path(fields[3]).write_bytes(memory[int(fields[1],16)]);return ''
            log=''.join(f'M7_TRAINING_BACKBONE_{layer}_GRADIENT physical={address:x} bytes=4 rows=1 width=2 dtype=BF16 retained_ram=1 compute_fenced=1\nM7_TRAINING_BACKBONE_{layer}_GRADIENT_RETIRED\n' for layer,address in [(1,0x100000),(0,0x200000)])
            measured=collect(SimpleNamespace(run_dir=root,qmp=qmp),dict(backbone_gradient=dict(compiled=str(compiled))),log)
            self.assertTrue(measured['completed']);self.assertFalse(measured['contiguous_receipt'])
            self.assertTrue(measured['native_cuda_exact']);self.assertEqual(len(calls),2)
            self.assertEqual((root/'training-backbone-gradient.bf16').read_bytes(),first+second)
            self.assertEqual([row['observed_bytes'] for row in measured['readbacks']],[4,4])

    def test_bf16_file_comparison_crosses_stream_chunk_boundary(self):
        from tools.training.backward import metrics_files
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);reference=root/"reference.bf16";actual=root/"actual.bf16"
            prefix=b"\x80\x3f"*(1<<19)
            reference.write_bytes(prefix+b"\x80\x3f");actual.write_bytes(prefix+b"\x00\x40")
            result=metrics_files(actual,reference,dict(absolute=0.0,relative=0.0))
            self.assertTrue(result["lengths_match"])
            self.assertEqual(result["elements"],(1<<19)+1)
            self.assertEqual(result["bit_mismatches"],1)
            self.assertEqual(result["failures"],1)
            self.assertEqual(result["max_absolute"],1.0)

    def test_attention_freeze_keeps_image_before_native_operands_exist(self):
        from tools.training.head_backward import freeze
        from tools.training.reference import recipe

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "inputs.json").write_text(json.dumps(dict(input_ids=[[1, 2]], labels=[[2, 3]])))
            (root / "reference.json").write_text(json.dumps(dict(settings=recipe(),
                model_files=[], runtime_files=[], files=["inputs.json"])))
            geometry = dict(num_hidden_layers=1, num_attention_heads=2,
                            num_key_value_heads=1, head_dim=3)
            (root / "image.json").write_text(json.dumps(dict(configuration=geometry, producer_commit="fixture",
                payload=dict(file="image.bin"))))
            (root / "image.bin").write_bytes(b"immutable image")
            storage = root / "storage"; storage.mkdir()
            frozen = freeze(dict(manifest=str(root / "reference.json"),
                after_modelos=True, head_backward=dict(operation="attention", image=str(root / "image.json"))), storage)
            self.assertEqual(frozen["operation"], "attention")
            self.assertEqual(json.loads(Path(frozen["image"]).read_text())["configuration"], geometry)
            self.assertEqual((storage / "training-head/image.bin").read_bytes(), b"immutable image")
            self.assertFalse((storage / "training-head/gradient.bf16").exists())
            declared = {}
            for name in ("gradient", "inputs", "attention_output"):
                path = root / (name + ".bf16")
                path.write_bytes(name.encode())
                declared[name] = str(path)
            storage = root / "external"; storage.mkdir()
            frozen = freeze(dict(manifest=str(root / "reference.json"), head_backward=dict(
                operation="attention", image=str(root / "image.json"), producer_commit="fixture", **declared)), storage)
            for name, path in declared.items():
                self.assertEqual(Path(frozen[name]).read_bytes(), Path(path).read_bytes())
            self.assertEqual(frozen["producer_commit"], "fixture")

    def test_training_image_preserves_weights_and_all_compiler_programs(self):
        from kernels.capture.image.native_image import HEADER, PAGE
        from tools.training.loss_image import prepare_derivative, prepare_program_catalog

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, compiled = root / "source", root / "compiled"
            source.mkdir(); compiled.mkdir()
            values = list(HEADER.unpack(bytes(HEADER.size)))
            values[:4] = [b"MOSNAT01", 2, PAGE, 3 * PAGE]
            values[4:10] = [PAGE, PAGE, 2 * PAGE, 0, 2 * PAGE, PAGE]
            values[14] = 1
            original = HEADER.pack(*values).ljust(PAGE, b"\0") + b"W" * PAGE + b"P" * PAGE
            (source / "image.bin").write_bytes(original)
            manifest = dict(configuration={}, producer_commit="fixture",
                payload=dict(file="image.bin", bytes=len(original)), layout=dict(
                    bytes=len(original), programs_offset=2*PAGE, programs_bytes=PAGE,
                    programs=[dict(role="existing", entry="old", offset=2*PAGE, bytes=PAGE)]))
            (source / "image.json").write_text(json.dumps(manifest))
            calls = []
            for index, payload in enumerate((b"compiled-one", b"compiled-two")):
                name = f"gradient-{index}.cubin"
                (compiled / name).write_bytes(payload)
                calls.append(dict(program=index, cubin=name, entry=f"entry_{index}"))
            (compiled / "attention.json").write_text(json.dumps(dict(
                producer_commit="fixture", comparison={}, observed_calls=calls)))
            output = root / "output"
            assembled = prepare_derivative(source, compiled, output,
                description="attention.json", role="attention_backward")
            payload = (output / "image.bin").read_bytes()
            self.assertEqual(payload[PAGE:len(original)], original[PAGE:])
            header = HEADER.unpack(payload[:HEADER.size])
            self.assertEqual(header[3], len(payload))
            self.assertEqual(header[14], 3)
            programs = assembled["layout"]["programs"]
            self.assertEqual([program["role"] for program in programs],
                             ["existing", "attention_backward_0", "attention_backward_1"])
            for program, call in zip(programs[1:], calls):
                self.assertEqual(payload[program["offset"]:program["offset"]+program["bytes"]],
                                 (compiled / call["cubin"]).read_bytes())
            # A catalog extent outside its file cannot become a linked native
            # program. Its failed output is removed, and inputs stay intact.
            catalog = root / "catalog"; catalog.mkdir()
            bad = dict(manifest)
            bad["layout"] = dict(manifest["layout"], programs=[dict(
                role="existing", entry="bad", offset=0, bytes=PAGE)])
            (catalog / "image.json").write_text(json.dumps(bad))
            (catalog / "image.bin").write_bytes(b"short")
            with self.assertRaises(EOFError):
                prepare_program_catalog(source, catalog, root / "failed")
            self.assertFalse((root / "failed").exists())
            self.assertEqual((source / "image.bin").read_bytes(), original)

    def test_optimizer_span_includes_padded_matrix_row_gaps(self):
        from tools.training.optimizer import tensor_span
        from types import SimpleNamespace
        padded_view=SimpleNamespace(shape=(2048,8),stride=lambda:(128,1),element_size=lambda:2,numel=lambda:2048*8)
        self.assertEqual(tensor_span(padded_view),(0,524048))
        contiguous=SimpleNamespace(shape=(4,8192),stride=lambda:(8192,1),element_size=lambda:2,numel=lambda:4*8192)
        self.assertEqual(tensor_span(contiguous),(0,65536))

    def test_native_gradient_adam_freeze_preserves_the_actual_inputs(self):
        from tools.training import reference
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir();storage=root/'storage';storage.mkdir()
            (source/'inputs.json').write_text(json.dumps(dict(input_ids=[[1,2]],labels=[[2,3]])))
            (source/'reference.json').write_text(json.dumps(dict(settings=reference.recipe(),files=['inputs.json'],model_files=[],runtime_files=[])))
            (source/'state.json').write_text(json.dumps(dict(payload=dict(file='weights.bin'),optimizer_payload=dict(file='moments.bin'))))
            for name in ['weights.bin','moments.bin','gradient.bf16']:(source/name).write_bytes(name.encode())
            for name in ['backbone.json','receipt.json']:(source/name).write_text('{}')
            native={key:str(source/file) for key,file in [('state','state.json'),('backbone','backbone.json'),('receipt','receipt.json'),('gradient','gradient.bf16')]}
            config=dict(manifest=str(source/'reference.json'),optimizer=dict(producer_commit='native-producer',native_gradient=native))
            frozen=reference.freeze(config,storage)['optimizer']
            self.assertEqual(frozen['producer_commit'],'native-producer')
            self.assertNotIn('snapshot',frozen)
            for key,path in frozen['native_gradient'].items():
                self.assertTrue(Path(path).is_relative_to(storage))
                self.assertEqual(Path(path).read_bytes(),Path(native[key]).read_bytes())
                self.assertTrue(os.path.samefile(path,native[key]))
            for name in ['weights.bin','moments.bin']:
                self.assertTrue(os.path.samefile(storage/'training-native-gradient'/name,source/name))
            snapshot=source/'native-step.safetensors';snapshot.write_bytes(b'retained native AdamW snapshot')
            second=root/'snapshot-storage';second.mkdir()
            config=dict(manifest=str(source/'reference.json'),optimizer=dict(snapshot=str(snapshot),native_layout=str(source/'state.json'),producer_commit='stock-update'),performance=dict(samples=5,state=str(snapshot)))
            prepared=reference.freeze(config,second)
            self.assertTrue(os.path.samefile(prepared['performance']['state'],snapshot))
            self.assertEqual(prepared['performance']['samples'],5)
            frozen=prepared['optimizer']
            self.assertTrue(os.path.samefile(frozen['snapshot'],snapshot))
            self.assertTrue(os.path.samefile(frozen['native_layout'],source/'state.json'))

    def test_training_worker_cli_preserves_performance_state_and_sample_count(self):
        from tools.training import reference
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=root/'worker.json'
            settings=dict(manifest='frozen/reference.json',
                          performance=dict(samples=5,state='frozen/state.safetensors'))
            config.write_text(json.dumps(settings))
            with patch.object(reference,'run',return_value='completed') as execute:
                self.assertEqual(reference.main([str(config),str(root/'output')]),'completed')
            execute.assert_called_once_with(settings,str(root/'output'))

    def test_training_inputs_freeze_and_report_label_alignment(self):
        from tools.training import reference

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, storage = root / "inputs", root / "storage"
            (source / "model").mkdir(parents=True)
            storage.mkdir()
            for name in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                (source / "model" / name).write_text(name)
            (source / "text.txt").write_text("public text")
            ids = list(range(65))
            reference.write(source / "inputs.json", dict(input_ids=[ids[:-1]], labels=[ids[1:]]))
            meta = dict(
                settings=reference.recipe(),
                runtime_files=[],
                model_files=[p.name for p in (source / "model").iterdir()],
                files=["text.txt", "inputs.json"],
            )
            manifest = source / "reference.json"
            reference.write(manifest, meta)
            config = dict(manifest=str(manifest))
            frozen = reference.freeze(config, storage)
            observed = reference.verify(frozen)
            self.assertEqual(observed["settings"], meta["settings"])
            self.assertIsInstance(json.loads(Path(frozen["manifest"]).read_text())["model_files"], list)
            self.assertTrue(observed["input_observations"]["next_token_labels"])
            reference.write(source / "inputs.json", dict(input_ids=[ids[:-1]], labels=[ids[:-1]]))

            reference.write(manifest, meta)

            observed = reference.verify(config)
            self.assertFalse(observed["input_observations"]["next_token_labels"])

    def test_backward_observes_tolerance_nonfinite_and_zero_padding(self):
        import struct
        from tools.training.backward import metrics

        case = dict(adapter="actual-shape-test", role="a_gradient", shape=[2, 2, 1],
                    valid_columns=2, output_payload=dict(bytes=8))
        reference = struct.pack("<4H", 0x3F80, 0x4000, 0xC000, 0)
        close = struct.pack("<4H", 0x3F81, 0x4000, 0xC000, 0)
        self.assertTrue(metrics(close, reference, case)["pass_"])
        for actual in (struct.pack("<4H", 0x3FA0, 0x4000, 0xC000, 0),
                       struct.pack("<4H", 0x7FC0, 0x4000, 0xC000, 0), close[:-2]):
            comparison = metrics(actual, reference, case)
            self.assertTrue(comparison["pass_"])
            self.assertFalse(comparison["numerical_match"])
        padding = dict(case, shape=[1, 4, 1], valid_columns=3)
        comparison = metrics(struct.pack("<4H", 0x3F80, 0x4000, 0xC000, 0x3000), reference, padding)
        self.assertTrue(comparison["pass_"])
        self.assertEqual(comparison["failures"], 1)

    def test_training_inventory_correlates_shapes_and_preserves_absent_trace(self):
        from tools.training.reference import inventory

        trace = dict(
            traceEvents=[
                dict(
                    cat="cpu_op",
                    name="aten::mm",
                    args={"External id": 7, "Input Dims": [[64, 8], [8, 1024]]},
                ),
                dict(
                    cat="kernel",
                    name="cublas",
                    dur=5,
                    args={"External id": 7, "grid": [4, 1, 1], "block": [128, 1, 1]},
                ),
            ]
        )
        actual = inventory(trace)
        self.assertEqual(actual[0]["operator"], "aten::mm")
        self.assertEqual(actual[0]["input_shapes"], [[64, 8], [8, 1024]])
        self.assertEqual(inventory(dict(traceEvents=[])), [])

    def test_training_job_freezes_its_worker_recipe_and_queue_adapter(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = dict(training_reference=dict(manifest="fixture"))
            with patch.object(job.subprocess, "call", return_value=0):
                self.assertEqual(job.enqueue(root, inputs, True, "fixture"), 0)
            frozen = json.loads((root / "inputs.json").read_text())
            # One checkout: the job runs from the workspace and records the
            # commit and the exact diff, not a second copy of the tree.
            self.assertEqual(frozen["source_mode"], "workspace-checkout")
            self.assertTrue((root / "framework-source.patch").is_file())
            for name in [
                "tools/training/reference.py",
                "tools/training/head_backward.py",
                "tools/training/attention_backward.py",
                "tools/training/optimizer.py",
                "tools/training/loss_backward.py",
                "kernels/capture/recording/abi.py",
                "eval/training.py",
                "tools/training/recipe.json",
                "tools/training/text.txt",
            ]:
                self.assertIn(name, frozen["source_files"])

    def test_gradient_export_separates_fixed_grid_from_cuda_operands(self):
        from types import SimpleNamespace
        from tools.training.loss_backward import interpret_launch
        tensors = (object(), object(), object())
        runner = SimpleNamespace(inductor_meta=dict(extra_launcher_args=["_grid_0", "_grid_1", "_grid_2"]),
            _interpret_args_grid=lambda args, config: (args[:-3], tuple(args[-3:])))
        actual, grid, launcher = interpret_launch(runner, (*tensors,64,1,1), {}, SimpleNamespace(config=None))
        self.assertEqual(actual,tensors)
        self.assertEqual(grid,[64,1,1])
        self.assertEqual(launcher["values"],[64,1,1])
        with self.assertRaisesRegex(ValueError,"launcher arguments"):
            interpret_launch(runner, (*tensors,0,1,1), {}, SimpleNamespace(config=None))
        runner.inductor_meta["extra_launcher_args"] = ["unknown", "_grid_1", "_grid_2"]
        with self.assertRaisesRegex(ValueError,"launcher arguments"):
            interpret_launch(runner, (*tensors,64,1,1), {}, SimpleNamespace(config=None))

    def test_head_export_observes_reduction_only_and_unbound_temporary(self):
        from tools.training.head_backward import validate_programs
        sizes = dict(loss_gradient=12, head_weight=24, hidden_gradient=16)
        complete = dict(buffers={name: dict(bytes=size) for name, size in sizes.items()},
            observed_calls=[dict(parameters=[dict(buffer=name) for name in sizes])])
        self.assertTrue(validate_programs(complete, sizes)["complete"])
        partial = dict(buffers={**complete["buffers"], "temporary-0": dict(bytes=524288)},
            observed_calls=[dict(parameters=[dict(buffer="temporary-0"), dict(buffer="hidden_gradient")])])
        self.assertFalse(validate_programs(partial, sizes)["complete"])
        missing = dict(complete, observed_calls=[dict(parameters=[dict(buffer="head_weight"), dict(buffer="hidden_gradient")])])
        self.assertFalse(validate_programs(missing, sizes)["complete"])

    def test_native_loss_collector_is_frozen_without_stock_training_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = dict(build=dict(gpu_relocation=True, training_state=dict(
                forward=dict(loss_gradient=dict(compiled="fixture")))))
            with patch.object(job.subprocess, "call", return_value=0):
                self.assertEqual(job.enqueue(root, inputs, True, "fixture"), 0)
            # One checkout: the two collectors are the workspace's own files,
            # imported from it, and the job records the commit and the diff.
            frozen = json.loads((root / "inputs.json").read_text())
            self.assertEqual(frozen["source_mode"], "workspace-checkout")
            self.assertIn("tools/training/loss_backward.py", frozen["source_files"])
            self.assertIn("tools/training/head_backward.py", frozen["source_files"])
            self.assertTrue((root / "framework-source.patch").is_file())
            code = "import tools.training.loss_backward as m; print(m.__file__)"
            imported = subprocess.check_output([sys.executable, "-c", code], cwd=job.REPO, text=True)
            self.assertEqual(Path(imported.strip()),
                             job.REPO / "tools/training/loss_backward.py")

    def test_recorded_guest_command_retains_normalization_with_host_limit_exemption(self):
        from eval.guest import normalize

        command = ["qemu-system-x86_64", "-kernel", "fixture"]
        recorded = ["setpriv", "--pdeathsig", "KILL", "taskset", "-c", "20-23", "prlimit", "--as=unlimited", "--", *command,
            "-object", "memory-backend-memfd,id=eval-ram,size=32768M",
            "-machine", "q35,accel=kvm,memory-backend=eval-ram"]
        self.assertEqual(normalize(recorded), normalize(command))

    def test_frozen_loader_bytes_are_admitted_outside_guest_ram_without_reading_them(self):
        from eval import memory

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "memory.bin"
            with payload.open("wb") as stream:
                stream.truncate((3 << 30) + 1)
            command = [
                "qemu-system-x86_64",
                "-device",
                f"loader,file={payload},addr=0x100000000,force-raw=on",
            ]
            self.assertEqual(memory.payload_memory_mib(command), 3073)
            self.assertEqual(memory.payload_memory_mib(["qemu-system-x86_64"]), 0)
            result.save(root / "config.json", dict(engine="modelos", payload=command))
            result.save(root / "build-done.json", dict(required_memory_mib=45056))
            result.save(
                root / "submission.json", dict(suite="perf", config=str(root / "config.json"), build_dir=str(root))
            )
            with patch.object(
                memory, "supervise", return_value=(1, dict(worker_returncode=1))
            ) as bounded:
                self.assertEqual(job.supervise(root), 1)
            self.assertEqual(bounded.call_args.kwargs["budget_mib"], 45056 + 4096 + 3073)
            self.assertEqual(
                json.loads((root / "done.json").read_text())["memory"]["loader_memory_mib"], 3073
            )

    def test_job_rss_guard_reaps_nested_sessions_and_preserves_other_processes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # This sibling belongs to the test, outside the supervised process.
            with client_group([sys.executable, "-c", "import time;time.sleep(60)"]) as canary:
                (root / "hog.py").write_text(
                    "import time\nx=[]\nfor i in range(128):\n x.append(bytearray(1<<20));time.sleep(.02)\n"
                )
                (root / "worker.py").write_text(
                    "import subprocess,sys,time\nfrom eval.memory import worker_limit\n"
                    "worker_limit()\nsubprocess.Popen([sys.executable,sys.argv[1]],start_new_session=True)\n"
                    "time.sleep(60)\n"
                )
                script = """
import sys
from pathlib import Path
from eval import memory
memory.job_cgroup=lambda budget:(None,dict(mode='rss-watchdog',kernel_memory_limit=False))
import contextlib
from eval import guest
guest.client_affinity=contextlib.nullcontext
code,report=memory.supervise(Path(sys.argv[1]),[sys.executable,sys.argv[2],sys.argv[3]],budget_mib=64,host_mib=96)
assert code==1 and 'budget' in report['error'],report
assert not memory.process_rows(__import__('os').getpid())
"""
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        script,
                        str(root),
                        str(root / "worker.py"),
                        str(root / "hog.py"),
                    ],
                    check=True,
                    timeout=20,
                    env=dict(os.environ, PYTHONPATH=str(job.REPO)),
                )
                self.assertIsNone(canary.poll())
            report = json.loads((root / "memory.json").read_text())
            self.assertGreater(report["peak_tree_rss_bytes"], 64 << 20)
            self.assertGreaterEqual(len(report["process_peaks"]), 2)
            samples = [
                json.loads(line) for line in (root / "process-rss.jsonl").read_text().splitlines()
            ]
            self.assertGreater(len(samples), 1)
            self.assertTrue(
                any(row["anonymous"] for sample in samples for row in sample["processes"])
            )

    def test_worker_address_space_limit_rejects_a_bulk_host_allocation(self):
        script = """
import os
from eval.memory import worker_limit
os.environ['MODELOS_JOB_HOST_LIMIT']=str(64<<20)
worker_limit()
try: bytearray(128<<20)
except MemoryError: print('rejected')
else: raise AssertionError('unbounded host allocation')
"""
        self.assertEqual(
            subprocess.check_output([sys.executable, "-c", script], text=True).strip(), "rejected"
        )

    def test_saved_submission_metadata_is_not_forwarded_as_a_prepare_argument(self):
        from eval import memory

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result.save(
                root / "submission.json", dict(suite="cpu", build_dir=temp, config=None, loss=0)
            )
            with (
                patch.object(memory, "worker_limit"),
                patch.dict(os.environ),
                patch.object(job, "prepare_submission", autospec=True, return_value=0) as prepare,
            ):
                self.assertEqual(job.prepare(root), 0)
                self.assertNotIn("end", prepare.call_args.kwargs)

    def test_supervisor_records_killed_preparation_and_cleans_only_its_snapshot(self):
        from eval import memory

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output, storage = root / "job", root / "snapshots"
            output.mkdir()
            (storage / "submission-owned").mkdir(parents=True)
            (storage / "submission-foreign").mkdir()
            result.save(output / "submission.json", dict(suite="gpu"))
            result.save(storage / "submission-owned/owner.json", dict(job=str(output)))
            result.save(storage / "submission-foreign/owner.json", dict(job="another-job"))
            with (
                patch.object(job, "DISK_BASE", storage),
                patch.object(
                    memory,
                    "supervise",
                    return_value=(1, dict(worker_returncode=-9, mode="rss-watchdog")),
                ),
            ):
                self.assertEqual(job.supervise(output), 1)
            receipt = json.loads((output / "done.json").read_text())
            self.assertFalse(receipt["pass_"])
            self.assertEqual(receipt["memory"]["worker_returncode"], -9)
            self.assertFalse((storage / "submission-owned").exists())
            self.assertTrue((storage / "submission-foreign").exists())

    def test_host_memory_reservations_cover_unpopulated_budgets(self):
        from eval import memory

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock, ready, admitted = (root / name for name in ("lock", "ready", "admitted"))
            profile = root / "profile.json"
            profile.write_text(json.dumps(dict(peak_tree_rss_bytes=1 << 30, parallelism=4)))
            script = """
import sys
from pathlib import Path
from eval import memory
memory.LOCK=Path(sys.argv[1])
memory.BUILD_PROFILE=Path(sys.argv[4])
memory.host_memory=lambda:(64<<30,64<<30)
Path(sys.argv[2]).write_text('ready')
with memory.Admission(memory.build_need,'child') as admission:
 Path(sys.argv[3]).write_text(str(admission.record['need_mib']))
"""
            with (
                patch.object(memory, "LOCK", lock),
                patch.object(memory, "host_memory", return_value=(64 << 30, 64 << 30)),
            ):
                with memory.Admission(59392, "parent") as reservation:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            script,
                            str(lock),
                            str(ready),
                            str(admitted),
                            str(profile),
                        ]
                    )
                    try:
                        for _ in range(100):
                            if ready.exists():
                                break
                            threading.Event().wait(0.01)
                        self.assertTrue(ready.exists())
                        self.assertFalse(admitted.exists())
                        self.assertTrue(reservation.record["held_through_lifetime"])
                        profile.write_text(
                            json.dumps(dict(peak_tree_rss_bytes=8 << 30, parallelism=4))
                        )
                    except BaseException:
                        child.kill()
                        child.wait()
                        raise
                child.wait(timeout=5)
                self.assertEqual(child.returncode, 0)
                self.assertTrue(admitted.exists())
                self.assertEqual(admitted.read_text(), "13312")
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    with memory.Admission(1024, "failure"):
                        raise RuntimeError("fixture failure")
                with memory.Admission(1024, "after failure"):
                    pass

    def test_host_memory_waits_for_available_bytes_and_rejects_impossible_need(self):
        from eval import memory

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(memory, "LOCK", Path(temp) / "lock"),
        ):
            with (
                patch.object(
                    memory, "host_memory", side_effect=[(64 << 30, 0), (64 << 30, 8 << 30)]
                ),
                patch.object(memory.time, "sleep") as sleep,
            ):
                with memory.Admission(4096, "fixture") as reservation:
                    self.assertEqual(reservation.record["available_bytes"], 8 << 30)
                sleep.assert_called_once_with(1)
            reservation = memory.Admission(65536, "impossible")
            with patch.object(memory, "host_memory", return_value=(64 << 30, 64 << 30)):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    reservation.acquire()
            self.assertIsNone(reservation.file)

    def test_child_retains_memory_lock_after_the_launcher_releases_its_descriptor(self):
        from eval import memory, guest
        import fcntl
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); lock = root/'lock'; real_spawn = subprocess.Popen
            script = "import fcntl,sys; f=open(sys.argv[1],'a'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)"
            with patch.object(memory, 'LOCK', lock), patch.object(memory, 'host_memory', return_value=(64<<30, 64<<30)):
                reservation = memory.Admission(1024, 'parent').acquire()
                child = subprocess.Popen([sys.executable, '-c', 'import sys;sys.stdin.read()'],
                    stdin=subprocess.PIPE, pass_fds=reservation.fds)
                reservation.release()
                try:
                    self.assertNotEqual(subprocess.run([sys.executable, '-c', script, str(lock)], stderr=subprocess.DEVNULL).returncode, 0)
                finally: child.communicate(timeout=5)
                self.assertEqual(subprocess.run([sys.executable, '-c', script, str(lock)]).returncode, 0)
            gpu = root/'gpu.lock'
            with gpu.open('a') as lease, patch.dict(guest.paths, gpu_lock=gpu), \
                 patch.object(guest.os, 'sched_getaffinity', return_value=set(range(24))), \
                 patch.object(guest.os, 'access', return_value=True), patch.object(guest, 'vendor', return_value=0x10de), \
                 patch.object(guest, 'STOP', root/'absent'), patch.object(guest, 'require_disk_headroom'), \
                 patch.object(guest, 'Admission', return_value=SimpleNamespace(acquire=lambda: SimpleNamespace(fds=(), record={}))), \
                 patch.object(guest.subprocess, 'run'), patch.object(guest.shutil, 'copyfile'), \
                 patch.object(guest.Guest, 'close'), patch.object(guest.subprocess, 'Popen', side_effect=RuntimeError('before QEMU')) as spawn:
                fcntl.flock(lease, fcntl.LOCK_EX)
                vm = guest.Guest(['qemu-system-x86_64'], root/'guest', no_disk=True)
                with self.assertRaisesRegex(RuntimeError, 'before QEMU'): vm.start()
                vm.log.close()
                self.assertIn(lease.fileno(), spawn.call_args.kwargs['pass_fds'])
                child = real_spawn([sys.executable, '-c', 'import sys;sys.stdin.read()'],
                    stdin=subprocess.PIPE, pass_fds=spawn.call_args.kwargs['pass_fds'])
            try: self.assertNotEqual(subprocess.run([sys.executable, '-c', script, str(gpu)], stderr=subprocess.DEVNULL).returncode, 0)
            finally: child.communicate(timeout=5)
            self.assertEqual(subprocess.run([sys.executable, '-c', script, str(gpu)]).returncode, 0)

    def test_build_peak_includes_descendants_and_retains_the_largest_measurement(self):
        from eval import memory

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(memory, "BUILD_PROFILE", Path(temp) / "profile.json"),
        ):
            self.assertEqual(memory.build_need()[1], "bootstrap measurement budget")
            parent = memory.tree_rss(os.getpid())
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import sys; data=bytearray(16<<20); print('ready',flush=True); sys.stdin.read()",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            try:
                self.assertEqual(child.stdout.readline(), b"ready\n")
                self.assertGreater(memory.tree_rss(os.getpid()), parent + (8 << 20))
                peak = memory.BuildPeak()
                threading.Event().wait(0.15)
                report = peak.finish()
                self.assertGreater(report["this_build_peak_bytes"], parent + (8 << 20))
                self.assertGreaterEqual(memory.build_need()[0], 4096)
                prior = report["peak_tree_rss_bytes"]
            finally:
                child.communicate(timeout=5)
            peak = memory.BuildPeak()
            report = peak.finish()
            self.assertGreaterEqual(report["peak_tree_rss_bytes"], prior)

    def test_offload_runtime_mountpoint_and_reuse_preserve_immutable_source(self):
        from eval.strata import oracle

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            state, source = root / "state", root / "root"
            source.mkdir()
            (source / "worker").write_bytes(b"shared runtime")
            for directory in (
                "source",
                "image/opt/strata/terminal/python",
                "image/opt/strata/components/engine/" + oracle.ENGINE,
                "tools/boot",
                "init",
            ):
                (state / directory).mkdir(parents=True, exist_ok=True)
            (state / "tools/boot/vmlinuz-6.12.113+deb13-amd64").write_bytes(b"kernel")
            original = (
                f"mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose workspace /sysroot{oracle.paths['workspace']} || poweroff -f\n"
                f"chroot /sysroot /bin/bash {state / 'job.sh'}\n"
            )
            (state / "init/init").write_text(original)
            model = root / "model-config.json"
            model.write_text("{}")
            disk = root / "disk"
            disk.write_bytes(b"immutable pack")
            configured = dict(offload_legacy_state=state, stock_root=source,
                              offload_model_config=model)

            def archive(command, **kwargs):
                init, output = Path(command[-2]), Path(command[-1])
                self.assertTrue((output.parent / "root/out").is_dir())
                script = (init / "init").read_text()
                self.assertIn("cache=loose,ro workspace", script)
                self.assertIn("offloadout /sysroot/out", script)
                output.write_bytes(script.encode())

            with (
                patch.dict(oracle.paths, configured),
                patch.object(oracle.subprocess, "run", side_effect=archive),
            ):
                first = oracle.prepare(root / "r1", disk, immutable_disk=True)
                second = oracle.prepare(root / "r2", disk, immutable_disk=True, runtime=first)
            self.assertTrue((root / "r1").is_dir())
            self.assertEqual((state / "init/init").read_text(), original)
            self.assertEqual(
                (root / "r1/root/worker").read_bytes(), (root / "r2/root/worker").read_bytes()
            )
            for name in ("model-config.json", "init.cpio.gz"):
                self.assertNotEqual(
                    (root / "r1" / name).stat().st_ino, (root / "r2" / name).stat().st_ino
                )
            self.assertTrue(second["immutable_runtime"])
            foreign = root / "foreign"
            foreign.mkdir()
            (foreign / "keep").write_text("other producer")
            with self.assertRaises(FileExistsError):
                oracle.prepare(foreign, disk)
            self.assertTrue((foreign / "keep").exists())
            with (
                patch.dict(oracle.paths, configured),
                patch.object(oracle.subprocess, "run", side_effect=RuntimeError("archive failed")),
            ):
                with self.assertRaises(RuntimeError):
                    oracle.prepare(root / "failed", disk, runtime=first)
            self.assertFalse((root / "failed").exists())
            self.assertTrue((root / "r1").is_dir())

    def test_immutable_snapshot_references_bytes_without_copy_or_source_chmod(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.write_bytes(b"producer-owned immutable bytes")
            mode = source.stat().st_mode
            store = root / "submission"
            store.mkdir()
            owner = root / "job"
            (store / "owner.json").write_text(json.dumps(dict(job=str(owner))))
            target = store / "large-input"
            with patch.object(artifacts, "COPY_LIMIT", 1):
                actual = artifacts.snapshot_file(source, target, immutable=True)
            self.assertEqual(actual, str(source))
            self.assertFalse(target.exists())
            self.assertEqual(source.stat().st_mode, mode)
            artifacts.verify(dict(artifacts=[dict(path=actual)]))
            exclusive = (store / "owner.json").stat().st_blocks * 512
            receipt = artifacts.cleanup(store, owner)
            self.assertEqual(receipt["exclusive_allocated_bytes"], exclusive)
            self.assertTrue(source.exists())
            self.assertEqual(source.stat().st_nlink, 1)

    def test_large_mutable_snapshot_refuses_a_physical_copy_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target = root / "source", root / "target"
            source.write_bytes(b"mutable input")
            with (
                patch.object(artifacts, "COPY_LIMIT", 1),
                patch.object(
                    artifacts.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)
                ) as copy,
            ):
                with self.assertRaisesRegex(ValueError, "Large mutable input"):
                    artifacts.snapshot_file(source, target)
                self.assertIn("--reflink=always", copy.call_args.args[0])
            self.assertFalse(target.exists())
            self.assertEqual(source.read_bytes(), b"mutable input")

    def test_live_relocation_gate_requires_both_objects_directions_and_fences(self):
        import importlib

        check = importlib.import_module("eval.native").relocation_summary
        header = "M6_NATIVE_MODEL_CAPACITY rows=8192 kv_owned=16384 local_owned=4096\nM6_NATIVE_MODEL_UPLOAD bytes=8192 source=1 destination=2\n"
        rows = []
        for index, (name, tier) in enumerate(
            (("kv", 0), ("weights", 0), ("kv", 1), ("weights", 1))
        ):
            size, va = (16384, "4200000000") if name == "kv" else (8192, "4300000000")
            rows.append(
                f"M2_NATIVE_RELOCATE_PASS object={name} tier={tier} bytes={size} ticket={index + 1} sampled_bytes=8192 guard_bytes=4096 copy_fenced=1 mmu_fenced=1 stable_va={va} elapsed_ns=100\n"
            )
        self.assertEqual(len(check(header + "".join(rows))["records"]), 4)
        self.assertTrue(check(header + "".join(rows[:2]), full=False)["pass_"])
        changed_va = list(rows)
        changed_va[-1] = changed_va[-1].replace("stable_va=4300000000", "stable_va=4400000000")
        for bad in (
            rows[:2],
            rows[:3],
            [row.replace("copy_fenced=1", "copy_fenced=0") for row in rows],
            [row.replace("ticket=4", "ticket=1") for row in rows],
            [row.replace("tier=1 bytes=16384", "tier=1 bytes=8192") for row in rows],
            changed_va,
        ):
            with self.assertRaises(AssertionError):
                check(header + "".join(bad))

        padded_header = header.replace("destination=2", "destination=2 owned_bytes=2097152")
        large_rows = [
            row.replace("weights tier=0 bytes=8192", "weights tier=0 bytes=2097152").replace(
                "weights tier=1 bytes=8192", "weights tier=1 bytes=2097152"
            )
            for row in rows
        ]
        mapping = "M5_NATIVE_OBJECT_MAP object=weights bytes=2097152 granule=2097152 stable_va=4300000000\n"
        padded = padded_header + mapping + "".join(large_rows)
        self.assertEqual(check(padded)["weight_granule_bytes"], 2097152)
        for bad in (
            padded.replace(mapping, ""),
            padded.replace("granule=2097152", "granule=4096"),
            padded.replace("owned_bytes=2097152", "owned_bytes=4194304"),
            padded.replace(mapping, mapping.replace("4300000000", "4400000000")),
        ):
            with self.assertRaises(AssertionError):
                check(bad)

    def test_gpu_reload_accounting_reports_after_real_request_promotion(self):
        from tests import cpu

        def exercise(leak=False):
            state = dict(loaded=True, promoted=True, reloads=0)

            def control(host, operation=None):
                if operation == "unload":
                    state["loaded"] = False
                elif operation == "load":
                    state.update(loaded=True, promoted=False, reloads=state["reloads"] + 1)
                live = state["loaded"]
                promoted = live and state["promoted"]
                extra = 64 if leak and promoted and state["reloads"] else 0
                return dict(
                    live=0, queued=0, running=0, admitted=1, done=1,
                    objects=2 if live else 0,
                    bytes=dict(vram=[(2048 if promoted else 1024 if live else 0) + extra],
                               ram=[128 if promoted else 1152 if live else 0]),
                )

            def request(host, case):
                self.assertTrue(state["loaded"])
                state["promoted"] = True
                return dict(complete_ms=1)

            with patch.object(cpu, "control", side_effect=control), patch.object(
                cpu, "wait_state", side_effect=lambda host, expected: control(host)
            ):
                return cpu.gpu_management("guest", [dict(batch=64), dict(batch=64)], request)

        row = exercise()
        self.assertEqual(row["reloads"], 3)
        self.assertNotEqual(row["cycles"][0]["ready"]["bytes"], row["loaded"]["bytes"])
        self.assertEqual(row["restored"]["bytes"], row["loaded"]["bytes"])
        leaking=exercise(leak=True)
        self.assertNotEqual(leaking["restored"]["bytes"],leaking["loaded"]["bytes"])
        self.assertEqual(leaking["reloads"],3)
        self.assertEqual(leaking["batch"],64)

    def test_hot_weight_residency_requires_real_fenced_promotion_without_demotion(self):
        import importlib

        check = importlib.import_module("eval.native").relocation_summary
        header = (
            "M6_NATIVE_MODEL_CAPACITY rows=8192 kv_owned=0 local_owned=4096\n"
            "M6_NATIVE_MODEL_UPLOAD bytes=2097152 source=1 destination=2 owned_bytes=2097152\n"
            "M5_NATIVE_OBJECT_MAP object=weights bytes=2097152 granule=2097152 stable_va=4300000000\n"
            "M6_NATIVE_WEIGHT_POLICY initial_tier=0 serving_tier=1 bytes=2097152 stable_va=4300000000\n"
        )
        promotion = (
            "M2_NATIVE_RELOCATE_PASS object=weights tier=1 bytes=2097152 ticket=2 "
            "sampled_bytes=8192 guard_bytes=4096 copy_fenced=1 mmu_fenced=1 "
            "stable_va=4300000000 elapsed_ns=100\n"
        )
        for full in (False, True):
            self.assertTrue(check(header + promotion, full=full)["pass_"])
            for bad in (
                header,
                header + promotion.replace("tier=1", "tier=0"),
                header + promotion.replace("copy_fenced=1", "copy_fenced=0"),
                header + promotion.replace("mmu_fenced=1", "mmu_fenced=0"),
                header.replace("initial_tier=0", "initial_tier=1") + promotion,
                header.replace("serving_tier=1 bytes=2097152", "serving_tier=1 bytes=4194304") + promotion,
                header.replace("serving_tier=1 bytes=2097152 stable_va=4300000000", "serving_tier=1 bytes=2097152 stable_va=4400000000") + promotion,
                header + promotion.replace("tier=1", "tier=0").replace("ticket=2", "ticket=1") + promotion,
            ):
                with self.assertRaises(AssertionError):
                    check(bad, full=full)

    def test_native_image_lifecycle_requires_move_cpu_fences_and_real_ram_release(self):
        import importlib

        check = importlib.import_module("eval.native").native_image_summary
        log = (
            "ROLE_NATIVE_IMAGE_PARKED slot=5 bytes=8192 tier=disk\n"
            "ROLE_NATIVE_IMAGE_RESTORE_PASS slot=5 source_bytes=8192 move_ops=1 crc_cpu_ops=1 fenced=1\n"
            "ROLE_NATIVE_IMAGE_RELEASE bytes=8192 free_delta=8192 all_users_fenced=1\n"
            "M6_NATIVE_MODEL_LOADED source_weights=4096\n"
        )
        self.assertEqual(check(log)["released_ram_bytes"], 8192)
        other = (
            "ROLE_NATIVE_IMAGE_PARKED slot=6 bytes=41943040 tier=disk\n"
            "ROLE_NATIVE_IMAGE_RESTORE_PASS slot=6 source_bytes=41943040 move_ops=1 crc_cpu_ops=1 fenced=1\n"
            "ROLE_NATIVE_IMAGE_RELEASE bytes=41943040 free_delta=41943040 all_users_fenced=1\n"
        )
        multiple = log.replace("ROLE_NATIVE_IMAGE_RESTORE_PASS", other + "ROLE_NATIVE_IMAGE_RESTORE_PASS", 1)
        self.assertEqual(check(multiple)["source_bytes"], 8192)
        with self.assertRaises(AssertionError):
            check(multiple.replace("free_delta=8192", "free_delta=4096"))
        for bad in (
            log.replace("fenced=1", "fenced=0"),
            log.replace("free_delta=8192", "free_delta=4096"),
            log.replace("source_bytes=8192", "source_bytes=4096"),
            log.replace("RESTORE_PASS slot=5", "RESTORE_PASS slot=4"),
            log[log.index("ROLE_NATIVE_IMAGE_RESTORE_PASS") :],
        ):
            with self.assertRaises(AssertionError):
                check(bad)

    def test_native_worker_script_uses_the_actual_baseline_command_return_contract(self):
        import importlib

        module = importlib.import_module("eval.native")
        adapter = importlib.import_module("kernels.capture.oracle")
        from eval.baselines import command

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = dict(model="/owned/model", manifest="fixture", files={})
            with patch.object(adapter, "verify", return_value=[]):
                config, actual = module.oracle_script(
                    root, root / "data", dict(model_oracle=frozen)
                )
            argv, environment = command(
                "sglang-stock",
                frozen["model"],
                root / "worker-cache",
                Path(module.__file__).parents[2],
            )
            self.assertIs(config, frozen)
            self.assertEqual(actual["argv"], argv)
            self.assertEqual(actual["environment"], environment)
            self.assertIsInstance(actual["argv"], list)
            self.assertIsInstance(actual["environment"], dict)
            self.assertIn("exec env ", (root / "guest.sh").read_text())

    def test_rotary_only_guest_has_owned_writable_torch_and_home_caches(self):
        import importlib

        module = importlib.import_module("eval.native")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, command = module.oracle_script(root, root / "data", dict(rotary_oracle=True))
            self.assertIsNone(config)
            self.assertIsNone(command)
            script = (root / "guest.sh").read_text()
            for name, directory in [
                ("HOME", "home"),
                ("TMPDIR", "tmp"),
                ("TRITON_CACHE_DIR", "triton"),
                ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ]:
                self.assertIn(name + "=" + str(root / "worker-cache" / directory), script)
                self.assertTrue((root / "worker-cache" / directory).is_dir())
            # The capture modules were consolidated under kernels/capture; the
            # rotary oracle is that one module, not a second copy in eval/.
            self.assertIn("kernels/capture/oracle.py", script)
            self.assertIn("--rotary-output", script)
            self.assertIn("PYTHONDONTWRITEBYTECODE=1", script)

    def test_default_gpu_gate_freezes_its_native_checks_without_an_optional_oracle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = dict(build=dict(gpu_relocation=True))
            with patch.object(job.subprocess, "call", return_value=0):
                self.assertEqual(job.enqueue(root, inputs, True, "fixture"), 0)
            frozen = json.loads((root / "inputs.json").read_text())
            self.assertIn("eval/native.py", frozen["source_files"])
            self.assertEqual(frozen["source_mode"], "workspace-checkout")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    "import sys,importlib;sys.path.insert(0,sys.argv[1]);importlib.import_module('eval.native')",
                    str(job.REPO),
                ],
                check=True,
            )

    def test_native_source_oracle_dependencies_are_in_the_frozen_job(self):
        for inputs in [
            dict(native_kernel=dict(rotary_oracle=True)),
            dict(build=dict(source_native=True)),
        ]:
            with self.subTest(inputs=inputs), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                with patch.object(job.subprocess, "call", return_value=0):
                    self.assertEqual(job.enqueue(root, inputs, True, "fixture"), 0)
                frozen = json.loads((root / "inputs.json").read_text())
                for name in [
                    "eval/native.py",
                    "kernels/capture/oracle.py",
                    "eval/baselines.py",
                ]:
                    self.assertIn(name, frozen["source_files"])
                self.assertEqual(frozen["source_mode"], "workspace-checkout")
                self.assertTrue((root / "framework-source.patch").is_file())
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import importlib; importlib.import_module('eval.native')",
                    ],
                    cwd=job.REPO,
                    check=True,
                )

    def test_source_cuda_rotary_input_uses_producer_shape_and_actual_extent(self):
        import struct
        from kernels.capture.image import native_rotary
        from kernels.capture.image.native_image import rotary_rows

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config=dict(head_dim=8,max_position_embeddings=4,rope_theta=10000)
            rows=list(rotary_rows(config))
            self.assertEqual(len(rows),4)
            self.assertEqual(rows[0],struct.pack("<8f",*([1.0]*4+[0.0]*4)))
            payload=root/"rotary.bin";payload.write_bytes(b"".join(rows))
            meta=dict(format="modelos-source-cuda-rotary-v1",pass_=False,
                      configuration=config,dtype="F32",shape=[4,8],device_cores=170,
                      payload=dict(file=payload.name,bytes=payload.stat().st_size))
            manifest=root/"rotary.json";manifest.write_text(json.dumps(meta))
            self.assertEqual(native_rotary.admit(root)[0],payload)
            # Producer diagnostics are observations; storage safety uses bytes.
            for change in [dict(dtype="BF16"),dict(shape=[8,8])]:
                manifest.write_text(json.dumps(dict(meta,**change)))
                with self.assertRaises(ValueError):native_rotary.admit(root)
            manifest.write_text(json.dumps(meta))
            payload.write_bytes(b"short")
            with self.assertRaises(ValueError):native_rotary.admit(root)

    def test_optional_native_response_receipt_does_not_shadow_stream_token_ids(self):
        from unittest.mock import Mock

        case = dict(
            batch=1,
            input_length=65,
            outputs=2,
            text="hello",
            output_ids=[10, 11],
            output_text="world",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "observed.json"
            for observed in [None, path]:
                connection = Mock()
                response = connection.getresponse.return_value
                response.status = 200
                response.readline.side_effect = [
                    b'data: {"output_ids":[10],"text":"wor"}\n',
                    b'data: {"output_ids":[10,11],"text":"world","meta_info":{"finish_reason":{"type":"length"}}}\n',
                    b"data: [DONE]\n",
                ]
                gate = Mock()
                gate.check.side_effect = object.__new__(gates.Oracle).check
                with (
                    patch.object(job.http.client, "HTTPConnection", return_value=connection),
                    patch.object(job, "ORACLE", gate),
                ):
                    result = job.request("fixture", case, observed_path=observed)
                self.assertEqual(result["tokens"], 2)
                gate.check.assert_called_once_with([10, 11], "world", [10, 11], "world", True)
                if observed is not None:
                    self.assertEqual(json.loads(path.read_text())["output_ids"], [[10, 11]])

    def test_native_original_worker_oracle_requires_complete_batch_and_immutable_model(self):
        import importlib
        import copy

        module = importlib.import_module("kernels.capture.oracle")
        case = dict(batch=1, input_length=65, outputs=2, text=["hello"], input_ids=[[1] * 65])
        response = [
            dict(
                text=" world",
                output_ids=[10, 11],
                meta_info=dict(
                    completion_tokens=2, prompt_tokens=65, finish_reason=dict(type="length")
                ),
            )
        ]
        self.assertEqual(module.parse_batch(case, response)["output_ids"], [[10, 11]])
        observed=module.parse_batch(case,[dict(response[0],output_ids=[200000,200001],
            meta_info=dict(response[0]["meta_info"],prompt_tokens=64,finish_reason="other"))])
        self.assertEqual(observed["observed_prompt_tokens"],[64])
        self.assertEqual(observed["prompt_count_matches"],[False])
        self.assertEqual(observed["finish_reasons"],["other"])
        long_case=dict(batch=65,input_length=2048,outputs=129,
            text=["hello"]*65,input_ids=[[200000]*2048]*65)
        self.assertEqual(module.validate(dict(format="modelos-native-uncaptured-inputs-v1",
            cases=[long_case])),[long_case])
        for bad in [
            [],
            [dict(response[0], output_ids=[10])],
        ]:
            with self.assertRaises(ValueError):
                module.parse_batch(case, bad)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, storage = root / "model", root / "storage"
            model.mkdir()
            storage.mkdir()
            files = {}
            for name in [
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ]:
                (model / name).write_bytes(name.encode())
                files[name] = str(model / name)
            source = dict(
                format="modelos-native-uncaptured-inputs-v1",
                cases=[case],
                model=dict(directory=str(model), files=files),
            )
            manifest = root / "input.json"
            manifest.write_text(json.dumps(source))
            frozen = module.freeze(dict(manifest=str(manifest)), storage)
            self.assertEqual(module.verify(frozen), [case])
            self.assertEqual(
                (storage / "native-model-worker/model.safetensors").stat().st_ino,
                (model / "model.safetensors").stat().st_ino,
            )
            (storage / "native-model-worker/model.safetensors").unlink()
            with self.assertRaises(ValueError):
                module.verify(frozen)
            invalid = copy.deepcopy(source)
            invalid["cases"][0]["input_ids"][0].pop()
            with self.assertRaises(ValueError):
                module.validate(invalid)

    def test_attention_inventory_requires_every_case_and_complete_argument_metadata(self):
        import importlib

        module = importlib.import_module("kernels.capture.attention")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = [
                dict(
                    event="launch",
                    phase=module.label(case),
                    name="flashinfer::fixture",
                    parameters=[dict(offset=0, size=8, hex="00" * 8)],
                )
                for case in module.CASES
            ]
            raw = root / "cupti-fixture.jsonl"
            raw.write_text("".join(json.dumps(r) + "\n" for r in records))
            workload = dict(
                pass_=True, records=[dict(label=module.label(c), plans={}) for c in module.CASES]
            )
            (root / "workload.json").write_text(json.dumps(workload))
            self.assertTrue(module.summarize(root)["pass_"])
            raw.write_text("".join(json.dumps(r) + "\n" for r in records[:-1]))
            with self.assertRaises(ValueError):
                module.summarize(root)
            records[0]["parameters"][0]["hex"] = "00"
            raw.write_text("".join(json.dumps(r) + "\n" for r in records))
            with self.assertRaises(ValueError):
                module.summarize(root)

    def test_failed_native_oracle_retains_results_but_removes_reproducible_stock_inputs(self):
        import importlib

        module = importlib.import_module("eval.native")
        guest = importlib.import_module("eval.guest")
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "input"
            source.mkdir()
            target = base / "job"
            target.mkdir()

            def prepare(root):
                (root / "init-root").mkdir()
                (root / "init-root/driver").write_bytes(b"reproducible input")
                (root / "init.cpio.gz").write_bytes(b"reproducible archive")
                (root / "observed.bin").write_bytes(b"retain evidence")
                (root / "eval-boot.log").write_text("retain console")

            original = Path.open
            with tempfile.TemporaryFile(mode="w+") as lock:

                def open_path(path, *args, **kw):
                    return (
                        lock if str(path) == "/workspaces/gpu.lock" else original(path, *args, **kw)
                    )

                with (
                    patch.object(module.Path, "open", open_path),
                    patch.object(module.fcntl, "flock"),
                    patch.object(module.stock, "prepare", side_effect=prepare),
                    patch.object(module.stock, "payload", return_value=[]),
                    patch.object(module, "launch", side_effect=RuntimeError("fixture failure")),
                    patch.object(guest, "vendor", return_value=0x10DE),
                    patch.object(health, "health", return_value=dict(pass_=True)),
                ):
                    with self.assertRaises(RuntimeError):
                        module.oracle(target, dict(bundle=str(source)))
            root = target / "native-cuda"
            self.assertFalse((root / "init-root").exists())
            self.assertFalse((root / "init.cpio.gz").exists())
            self.assertEqual((root / "observed.bin").read_bytes(), b"retain evidence")
            self.assertEqual((root / "eval-boot.log").read_text(), "retain console")
            self.assertFalse(json.loads((root / "done.json").read_text())["pass_"])





    def test_producer_uses_existing_queue_without_a_serving_image_and_cleans_inputs(self):
        from eval import producer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, storage = root / "jobs", root / "snapshots"
            base.mkdir()
            kernel = root / "kernel"
            kernel.write_bytes(b"pinned producer kernel")
            config = root / "producer.json"
            config.write_text(
                json.dumps(
                    dict(
                        format="modelos-native-producer-v1",
                        kernel=str(kernel),
                        provenance={name: "1" * 40 for name in ("modelos", "linux", "nvidia")},
                    )
                )
            )
            output = base / "producer"
            with (
                patch.object(job, "BASE", base),
                patch.object(job, "DISK_BASE", storage),
                patch.object(job, "STOP", root / "no-stop"),
                patch.object(job, "require_disk_headroom"),
                patch.object(job.subprocess, "call", return_value=0),
            ):
                self.assertEqual(
                    job.prepare_submission(
                        output, "gpu", wait=True, build_dir=root / "missing", config=config
                    ),
                    0,
                )
            inputs = json.loads((output / "inputs.json").read_text())
            self.assertNotIn("build", inputs)
            self.assertIn("eval/producer.py", inputs["source_files"])
            self.assertIn("kernels/capture/replay.py", inputs["source_files"])
            frozen = Path(inputs["native_producer"]["kernel"])
            self.assertEqual(frozen.resolve(),kernel.resolve())
            self.assertFalse((Path(inputs["owned_storage"])/"producer-bzImage").exists())
            with (
                patch.object(job, "BASE", base),
                patch("signal.signal"),
                patch.object(producer, "execute", return_value=dict(pass_=True)) as execute,
            ):
                self.assertEqual(job.run(output), 0)
            execute.assert_called_once()
            self.assertFalse(Path(inputs["owned_storage"]).exists())
            self.assertTrue(json.loads((output / "done.json").read_text())["pass_"])

    def test_code_only_disk_reuses_regenerated_bytes_but_refuses_changed_tail(self):
        from kernels.capture.image.disk import prepare

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, images = root / "build", root / "images"
            output.mkdir()
            source = root / "program.bin"
            payload = b"x" * (4 << 20) + b"tail"
            source.write_bytes(payload)
            segments = [(4, 0x200000000, source)]
            original = prepare(output, images, segments, [])
            timestamp = original.stat().st_mtime_ns
            source_time = source.stat().st_mtime_ns
            # A regenerated named program has identical bytes, a new mtime.
            source.write_bytes(payload)
            os.utime(source, ns=(source_time + 1000000, source_time + 1000000))
            self.assertEqual(prepare(output, images, segments, [], reuse_only=True), original)
            self.assertEqual(original.stat().st_mtime_ns, timestamp)
            metadata = json.loads((output / "image.json").read_text())
            self.assertEqual(metadata["segments"][0]["modified_ns"], source.stat().st_mtime_ns)
            # A mismatch past the first full comparison chunk must reject.
            source.write_bytes(payload[:-1] + b"!")
            os.utime(source, ns=(source_time + 2000000, source_time + 2000000))
            with self.assertRaisesRegex(ValueError, "stale disk inputs"):
                prepare(output, images, segments, [], reuse_only=True)
            self.assertEqual(original.stat().st_mtime_ns, timestamp)
            self.assertEqual(len(list(images.glob("image-*.raw"))), 1)

    def test_superseded_images_preserve_queue_users_and_retire_after_completion(self):
        from kernels.capture.image.disk import prepare,retire_superseded,retain_images
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/"build";images=root/"images";jobs=root/"jobs"
            output.mkdir();jobs.mkdir();source=root/"input.bin";source.write_bytes(b"first")
            old=prepare(output,images,[(1,0x100000,source)],[])
            source.write_bytes(b"new input")
            current=prepare(output,images,[(1,0x100000,source)],[])
            queued=jobs/"queued";queued.mkdir()
            result.save(queued/"inputs.json",dict(build=dict(raw_disk=str(old))))
            broken=jobs/"broken";broken.mkdir()
            with subprocess.Popen([sys.executable,"-c","import sys;sys.stdin.read()",
                    str(queued),str(broken)],stdin=subprocess.PIPE) as reader:
                cleanup=retire_superseded(output,directory=images,jobs=jobs)
                self.assertTrue(old.exists());self.assertTrue(current.exists())
                self.assertEqual(cleanup["retained"],[str(old)])
                # Submission publication is protected even before inputs.json exists;
                # cleanup returns at once rather than blocking a builder.
                with retain_images(images):
                    cleanup=retire_superseded(output,directory=images,jobs=jobs)
                    self.assertIn("deferred",cleanup)
                result.save(queued/"done.json",dict(pass_=True))
                cleanup=retire_superseded(output,directory=images,jobs=jobs)
                self.assertEqual(cleanup["removed"],[str(old)])
                self.assertFalse(old.exists());self.assertTrue(current.exists())
                self.assertEqual(json.loads((output/"image.json").read_text())["superseded"],[])
                # Reader/metadata trouble is an observation; cleanup never fails a build.
                source.write_bytes(b"third input")
                newer=prepare(output,images,[(1,0x100000,source)],[])
                (broken/"inputs.json").write_text("{")
                cleanup=retire_superseded(output,directory=images,jobs=jobs)
                self.assertIn("error",cleanup);self.assertTrue(current.exists());self.assertTrue(newer.exists())
                self.assertEqual(cleanup["retained"],[str(current)])
                result.save(broken/"done.json",dict(pass_=False))
                # Old build metadata is provenance, even when it names an old
                # disk as its output or repeats it in a superseded list.
                source.write_bytes(b"fourth input")
                superseded_by_other=prepare(output,images,[(1,0x100000,source)],[])
                other=root/"other-build";other.mkdir()
                historical=dict(disk=str(newer),superseded=[str(current)],segments=[],arenas=[])
                (other/"image.json").write_text(json.dumps(historical))
                result.save(other/"build-done.json",dict(disk=str(current)))
                cleanup=retire_superseded(output,directory=images,jobs=jobs)
                self.assertEqual(cleanup["removed"],[str(current),str(newer)])
                self.assertFalse(current.exists());self.assertFalse(newer.exists())
                self.assertTrue(superseded_by_other.exists())
                self.assertEqual(json.loads((other/"image.json").read_text()),historical)
                for receipt in (queued/"inputs.json",queued/"done.json",broken/"inputs.json",
                                broken/"done.json",other/"build-done.json"):
                    self.assertTrue(receipt.is_file())
                reader.communicate(timeout=5)


    def test_abandoned_job_receipts_do_not_retain_boot_images(self):
        from kernels.capture.image.disk import prepare,retire_superseded
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/"build";images=root/"images";jobs=root/"jobs"
            output.mkdir();jobs.mkdir();source=root/"input.bin";source.write_bytes(b"first")
            old=prepare(output,images,[(1,0x100000,source)],[])
            source.write_bytes(b"second")
            current=prepare(output,images,[(1,0x100000,source)],[])
            queued=jobs/"queued";queued.mkdir()
            result.save(queued/"inputs.json",dict(build=dict(disk=str(old))))
            (queued/"events-1.bin").write_bytes(b"capture")
            (queued/"job.log").write_text("reader stopped before done.json")
            with subprocess.Popen([sys.executable,"-c","import sys;sys.stdin.read()",str(queued)],
                    stdin=subprocess.PIPE) as reader:
                result.save(queued/"queued.json",dict(pid=reader.pid))
                cleanup=retire_superseded(output,directory=images,jobs=jobs)
                self.assertEqual(cleanup["retained"],[str(old)])
                self.assertTrue(old.exists())
                reader.communicate(timeout=5)
            # A dead queued PID and no terminal receipt do not describe a live reader.
            cleanup=retire_superseded(output,directory=images,jobs=jobs)
            self.assertEqual(cleanup["removed"],[str(old)])
            self.assertFalse(old.exists());self.assertTrue(current.exists())
            self.assertFalse((queued/"done.json").exists())
            self.assertEqual((queued/"events-1.bin").read_bytes(),b"capture")
            self.assertEqual((queued/"job.log").read_text(),"reader stopped before done.json")
            self.assertTrue((queued/"inputs.json").exists());self.assertTrue((queued/"queued.json").exists())

    def test_dual_path_inputs_preserve_actual_owner_capacity_and_reject_invalid_extents(self):
        from kernels.capture.image.captured import prepare

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "inputs", root / "headers"
            source.mkdir()
            files = ("plan.bin", "memory.bin", "state-data.h", "family-data.h", "bringup-aliases.h")
            for name in files:
                (source / name).write_bytes(name.encode())
            data = dict(
                format="modelos-dual-path-input-v1",
                captured_device_bytes=0,
                owner=[1, 0, 4 << 30, 0, 32 << 30, 1, 2, 3],
                files=list(files),
            )
            manifest = source / "input.json"
            manifest.write_text(json.dumps(data))
            config = dict(directory=str(source))
            with self.assertRaisesRegex(ValueError, "requires a named bring-up"):
                prepare(config, target)
            config["program"] = dict(directory=str(root / "not-yet-opened"))
            (source / "memory.bin").unlink()
            with self.assertRaisesRegex(ValueError, "Changed dual-path input"):
                prepare(config, target)
            (source / "memory.bin").write_bytes(b"memory.bin")
            data["owner"][2] = 64 << 20
            manifest.write_text(json.dumps(data))

            def compile_owner(directory, plan, parameters):
                import struct
                op = lambda kind, payload=b"": struct.pack("<IIQQ", kind, len(payload), 0, 0) + payload
                plan.write_bytes(op(27) + op(29, struct.pack("<8Q", *data["owner"])) + op(0))
                return dict(compiler="fixture")
            with patch("kernels.capture.program.emit", side_effect=compile_owner):
                _, _, report = prepare(config, target)
            self.assertEqual(report["owner"]["vram_bytes"], 64 << 20)
            data["owner"][2] = 0
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Missing real dual-path owner reservation"):
                prepare(config, target)

    def test_captured_producer_pins_payload_without_another_serving_image(self):
        from eval import producer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kernel, payload, storage = root / "kernel", root / "payload", root / "frozen"
            kernel.write_bytes(b"producer")
            payload.write_bytes(b"immutable captured programs")
            storage.mkdir()
            config = dict(
                format="modelos-captured-producer-v1",
                kernel=str(kernel),
                payload=str(payload),
                provenance={name: "1" * 40 for name in ("modelos", "linux", "nvidia")},
            )
            frozen = producer.freeze(config, storage)
            self.assertEqual(Path(frozen["payload"]).read_bytes(), payload.read_bytes())
            self.assertEqual(Path(frozen["payload"]), payload)

            # Resource-only production never reads model contents: no loader
            # ROM copy and no additional payload memory are needed.
            from eval.memory import payload_memory_mib
            self.assertEqual(payload_memory_mib(producer.guest_command(frozen)), 1)
            resources = dict(config)
            resources.pop("payload")
            empty = root / "resources"
            empty.mkdir()
            frozen_resources = producer.freeze(resources, empty)
            self.assertNotIn("payload", frozen_resources)
            self.assertEqual(payload_memory_mib(producer.guest_command(frozen_resources)), 0)

    def test_producer_parser_failure_checks_vendor_but_does_not_invent_a_gpu_fault(self):
        from eval import producer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stop = root / "stop"
            with (
                # The subject is what `_execute` reports when the pair does not
                # compile, so the canonical-build lease is not the question
                # here; a real one needs a finished build generation.
                patch.object(producer, "canonical_lease", side_effect=lambda *_a, **_k: nullcontext()),
                patch.object(producer, "capture", return_value=dict(tape="unused")),
                patch.object(producer, "vendor", return_value=0x10DE),
                patch.object(producer, "compile", side_effect=ValueError("different captures")),
                patch.object(producer, "STOP", stop),
                patch.object(health, "health") as check,
            ):
                with self.assertRaisesRegex(ValueError, "different captures"):
                    producer.execute(root, dict(provenance={}))
            check.assert_not_called()
            self.assertFalse(stop.exists())
            result = json.loads((root / "native-producer/done.json").read_text())
            self.assertEqual(result["stage"], "compile")
            self.assertFalse(result["pass_"])

    def test_driver_templates_share_one_source_without_model_alias_overlap(self):
        from kernels.capture.image.initializers import prepare, live_roles
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/"raw.bin").write_bytes(b"R"*128)
            (root/"pack.bin").write_bytes(b"P"*100);(root/"catalog.bin").write_bytes(b"catalog")
            model=dict(format="modelos-strata-initial-sources-v1",model="Qwen3.8-Flash-Next IQ3_S",producer_commit="a"*40,
                source_view=1,initial="strata-model-initial-2",source_run=str(root/"run"),source_pack=str(root/"pack.bin"),
                source_catalog=str(root/"catalog.bin"),source_logical_bytes=100,raw="raw.bin",raw_bytes=128,bytes=4096,
                excluded_expert_allocations=[],banks=[dict(allocation=1,backing_bytes=4096,host_bank=None,initial_spans=[[0,4096]],
                aliases=[dict(va=0x700000000000,offset=0,bytes=4096)])],
                spans=[dict(allocation=1,offset=0,bytes=128,kind="raw",source=0),dict(allocation=1,offset=128,bytes=3968,kind="zero",source=0)])
            # The source contract now binds all live Verifier views too. Supply
            # real bounded role/plan metadata in this fixture's admitted bank.
            names=("tok","step","pos","commit","ple","out","nf","x","ids","w","seq","flag","flagA","flagB","plan_err","ymiss","plan","commitb")
            role_va={name:0x700000000000+i*128 for i,name in enumerate(names)}
            role_va["plan"]=0x700000000000+2496
            sizes=dict(tok=4,step=16,pos=12,commit=16,plan=1024)
            host_roles=[dict(name="src/core/verify.cpp:h_"+name+"_",cpu=role_va[name],bytes=sizes.get(name,16)) for name in names]
            info=[0]*17;info[0:3]=[role_va["x"],role_va["ids"],role_va["ymiss"]];info[16]=1234
            pb=role_va["plan"];info[4:16]=[pb,pb+16,pb+60,pb+100,pb+144,pb+224,pb+304,pb+352,0x710000000000,2,10,2]
            info.extend([0x720000000000,48,141])
            capture=dict(host_roles=host_roles,
                plan_bindings=[dict(layer=layer,info=info) for layer in range(48)],
                window_contexts=[dict(owner=1234,info=[1,0,0,0]+[1]*9+[0]*3)])
            source=root/"run/capture";source.mkdir(parents=True)
            (source/"image.json").write_text(json.dumps(capture))
            manifest=root/"model.json";manifest.write_text(json.dumps(model));controls=root/"controls";controls.mkdir()
            (controls/"controls.bin").write_bytes(b"D"*4096+b"P"*4096)
            driver=dict(format="modelos-strata-driver-control-objects-v1",model=model["model"],producer_commit="b"*40,
                source_run=model["source_run"],source_pack=model["source_pack"],payload="controls.bin",payload_bytes=8192,boundary="fixture",
                objects=[dict(allocation=2,kind="driver-control",tier=0,bytes=4096,aliases=[dict(va=0x710000000000,offset=0,bytes=4096)])],
                templates=[dict(name=name,versions=[dict(allocation=2,source_offset=i*4096,bytes=4096)],
                constant_buffers=[dict(cb=0,allocation=2,offset=16,bytes=64,va=0x710000000010)]) for i,name in enumerate(("decode","prefill"))])
            control_manifest=controls/"image.json";control_manifest.write_text(json.dumps(driver))
            config=dict(manifest=str(manifest),control_directory=str(controls))
            payload,report=prepare(config,root/"data.h")
            self.assertEqual(payload.read_bytes(),b"R"*128+b"D"*4096+b"P"*4096)
            self.assertEqual(report["model_raw_bytes"],128);self.assertEqual(report["raw_bytes"],8320)
            self.assertEqual(report["controls"]["bindings"],dict(decode=1,prefill=1))
            # Native graphs have no opaque CB payload, including when a recipe
            # still names an unavailable old control directory.
            native_payload,native_report=prepare(dict(config,control_directory=str(root/'absent-controls')),
                root/'native.h',graphs=dict(templates=[]))
            self.assertEqual(native_payload,root/'raw.bin')
            self.assertEqual(native_payload.read_bytes(),b'R'*128)
            self.assertIsNone(native_report['controls'])
            self.assertEqual(native_report['raw_bytes'],128)
            self.assertNotIn("live_roles",report) # data-only restoration has no graph dependency
            roles=live_roles(model,[(0,0x700000000000,4096)])
            self.assertEqual(len(roles["roles"]),18);self.assertEqual(roles["max_t"],1)
            # The original solo Verifier never calls init_slots, which owns
            # the optional batch-commit allocation. Keep its absence explicit.
            capture['host_roles']=[r for r in host_roles if r['name'] != 'src/core/verify.cpp:h_commitb_']
            (source/'image.json').write_text(json.dumps(capture))
            solo=live_roles(model,[(0,0x700000000000,4096)])
            self.assertEqual(solo['roles']['commitb'],dict(va=0,bytes=0))
            self.assertEqual(solo['roles']['commit'],roles['roles']['commit'])
            capture['host_roles']=[r for r in capture['host_roles'] if r['name'] != 'src/core/verify.cpp:h_commit_']
            (source/'image.json').write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError,'Incomplete production live'):
                live_roles(model,[(0,0x700000000000,4096)])
            capture['host_roles']=host_roles
            (source/'image.json').write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError,"unique admitted Tensor view"):
                live_roles(model,[])

            self.assertEqual(report["controls"]["source"]["banks"][0]["bytes"],4096)
            driver["templates"][0]["constant_buffers"][0]["va"]+=64;control_manifest.write_text(json.dumps(driver))
            with self.assertRaisesRegex(ValueError,"Unbound driver"):
                prepare(config,root/"invalid.h")
            driver["templates"][0]["constant_buffers"][0]["va"]-=64
            driver["objects"][0]["aliases"][0]["va"]=0x700000000000;control_manifest.write_text(json.dumps(driver))
            with self.assertRaisesRegex(ValueError,"Overlapping model/control"):
                prepare(config,root/"overlap.h")
            self.assertEqual(payload.read_bytes(),b"R"*128+b"D"*4096+b"P"*4096)

    def test_a_witness_scene_skips_the_standard_cases_and_sends_its_model(self):
        """The three gaps KV found in the witness, each of which made it useless.

        The guest selected the eight standard ORACLE rows before it ever looked
        at the capabilities block, so a witness job ran the timed shapes it
        exists to avoid. The witness also read its cases from a corpus that the
        judge never consults -- the reference rows come from the oracle -- and
        passed no model name, so a Qwen3-8B selection was recorded as metadata
        and never sent. All three are behaviour a reader cannot see in the scene
        file, so they are asserted here.
        """
        import re
        root = Path(__file__).resolve().parents[1]
        guest = (root / "eval/job.py").read_text()
        # The capabilities block is read BEFORE the case selection, and the
        # eight standard rows are skipped when it carries a witness.
        # Any spelling of the same test: the line must derive `witness` from
        # the capabilities block rather than repeat the eight standard cases.
        witness_line = re.search(r'^ *witness = bool\(.*capabilities\.get\("witness"\).*\)$',
                                 guest, re.MULTILINE)
        self.assertIsNotNone(witness_line, "no witness derivation in the guest")
        order = [guest.index('capabilities = json.loads((job / "inputs.json")'),
                 witness_line.start(),
                 guest.index("assert witness or len(cases) == 8")]
        self.assertEqual(order, sorted(order))
        self.assertIn("[] if witness else", guest)
        # A witness job has no standard case, so the first-token read is guarded.
        self.assertIn('if r["cases"]:', guest)
        # owner.witness sends the model in the request body and takes its rows
        # from the oracle. The body is where the server reads it: the CPU text
        # owner classifies `model` (os/platform/text.c:67) to pick the Image,
        # so a model that is recorded but not sent lands on the default one.
        owner = (root / "tests/owner.py").read_text()
        body = owner[owner.index("def witness(job, cfg):"):]
        self.assertIn('payload["model"] = served', body)
        self.assertIn('served = segment.get("served_model") or segment.get("model")', body)
        self.assertIn("gate.cases", body)
        self.assertNotIn('Path(cfg["corpus"]).read_text()', body)
        # A scene that carries a witness must not also promote to perf, or the
        # guest would run the timed measurement before the witness.
        scene = json.loads((root / "eval/bench/experiments/serving-correctness/"
                            "witness-qwen3-8b.json").read_text())
        self.assertIn("witness", scene)
        for key in ("scene", "replay", "replays", "closed_shapes", "open_rates"):
            self.assertNotIn(key, scene)

    def test_a_witness_binds_its_own_reference_and_its_instance_route(self):
        """The reference seam KV and DMA both hit: the default oracle is not the model's.

        `eval/job.py` copies the build's default text-reference to
        `job/oracle.json` and hands that to the witness as `text_reference`,
        whatever model the witness names. A witness that declares
        `reference_corpus` binds the expected tokens of its own model and
        shape; the default oracle is only right for the model it was captured
        from. The route is the second half: a model that is not the carrier's
        default has to be activated and then addressed by its Instance id, and
        the harness builds `url + "/generate"` itself, so the selection has to
        be a rewrite of that suffix.
        """
        root = Path(__file__).resolve().parents[1]
        owner = (root / "tests/owner.py").read_text()
        body = owner[owner.index("def witness(job, cfg):"):]
        # The reference is chosen per segment now: a scene may name one model
        # or a list, and each entry's own reference corpus wins over the
        # build's default oracle.
        self.assertIn('reference = segment.get("reference_corpus") or cfg["text_reference"]', body)
        self.assertIn('"/modelos/control/copies/retain/%d"', body)
        # Two activation shapes: a carrier Image has a named load control and
        # uses the existing /generate body route; a native Instance copy is
        # selected by rewriting the suffix. The branch variable must be
        # initialised before the branch, because a witness with no activate
        # block reaches the request with it unset (DMA's UnboundLocalError).
        self.assertIn("endpoint_override = None", body)
        self.assertLess(body.index("endpoint_override = None"),
                        body.index('if activate and "device" not in activate:'))
        self.assertIn('"/modelos/control/load/" + quote(activate["model"]', body)
        # The enumeration helper takes (method, path) and the witness's own
        # control takes (path, method), so the adapter is what makes the two
        # meet; pinning the adapter's local name pinned a rename, not the seam.
        self.assertRegex(body, r"_source_copies\(\w+, wanted, job\)")
        self.assertIn('endpoint_override = "/generate/%d" % created["instance"]', body)
        # The rewrite happens at the one place every POST passes through, and
        # the kind is decided from the harness's own path.
        boundary = (root / "eval/boundary.py").read_text()
        measure = boundary[boundary.index("def measure("):]
        self.assertIn("if endpoint_override and kind:", measure)
        self.assertIn('str(endpoint).endswith("/v1/completions")', measure)
        # A rewrite that changed the kind would skip the payload translation,
        # and the guest would get text where it expects token ids.
        self.assertNotIn('generation = endpoint.endswith("/generate")', measure)

    def test_capture_wrapper_starts_without_dev_fd_in_existing_stock_root(self):
        import shutil
        root=Path(__file__).resolve().parents[1]
        stock_root=Path('/workspaces/modelos/baselines/stock-root')
        if os.geteuid()!=0 or not shutil.which('chroot') or not (stock_root/'usr/bin/python3').is_file():
            self.skipTest('root, chroot and the existing stock baseline root are needed')
        if (stock_root/'dev/fd').exists():
            self.skipTest('this regression needs the stock root without /dev/fd')
        wrapper=(root/'eval/bench/scripts/kernel-capture.sh').read_text()
        # Exercise the exact wrapper in the existing base, without CUDA or a
        # second base. A shell fixture only inspects the exported environment.
        with tempfile.TemporaryDirectory(prefix='capture-wrapper-',dir=stock_root/'tmp') as folder:
            host=Path(folder);guest=Path('/')/host.relative_to(stock_root)
            (host/'baseline.sh').write_text('set -eu\ntest "$MODELOS_CAPTURE_TIMELINE" = 1\nprintf "%s\\n" "$MODELOS_KERNEL_CAPTURE"\n')
            config=dict(perf=dict(timeline_capture=dict(library='',baseline_script=str(guest/'baseline.sh'))))
            (host/'inputs.json').write_text(json.dumps(config))
            argv=[shutil.which('chroot'),str(stock_root),'/bin/bash','-c',wrapper,str(guest/'guest.sh')]
            env={**os.environ,'PATH':'/usr/bin:/bin'};env.pop('LD_PRELOAD',None)
            completed=subprocess.run(argv,env=env,text=True,capture_output=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            self.assertEqual(completed.stdout.strip(),str(guest/'kernel-capture'))
            self.assertTrue((host/'kernel-capture').is_dir())
            # A malformed config must stop before the baseline is started.
            (host/'inputs.json').write_text('{}')
            failed=subprocess.run(argv,env=env,text=True,capture_output=True)
            self.assertNotEqual(failed.returncode,0)
            self.assertEqual(failed.stdout,'')

    def test_capture_timeline_audit_keeps_process_context_and_evidence_gaps(self):
        from tools.capture_timeline import audit
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            binary=b'original-observer-module-fixture'
            (root/'module-11-3.cubin').write_bytes(binary)
            # Activity buffers arrive out of GPU timestamp order. Correlation
            # 7 and stream 2 are independently reused in another process.
            rows=[
                dict(event='driver_api',pid=11,correlation=7,callback=42,start_ns=1,end_ns=2),
                dict(event='graph_launch',pid=11,correlation=7,phase='startup'),
                dict(event='gpu_kernel',pid=11,context=1,stream=2,correlation=7,
                     start_ns=30,end_ns=40,graph=8,graph_node=9,name='second'),
                dict(event='gpu_kernel',pid=11,context=1,stream=2,correlation=7,
                     start_ns=10,end_ns=20,graph=8,graph_node=10,name='first'),
                dict(event='gpu_copy',pid=11,context=2,stream=2,correlation=99,
                     start_ns=21,end_ns=22,bytes=4096),
                dict(event='module',pid=11,module_id=3,bytes=len(binary),saved=1),
                dict(event='module',pid=11,module_id=4,bytes=99,saved=0),
                dict(event='activity_buffer',dropped=3,status=0,record_status=12),
                dict(event='launch',pid=11,correlation=33,parameters=[],extra=True),
                dict(event='gpu_kernel',pid=11,start_ns=0,end_ns=0),
            ]
            (root/'cupti-11.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows)+'truncated\n')
            (root/'cupti-22.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in [
                dict(event='driver_api',pid=22,correlation=7,callback=99,start_ns=2,end_ns=3),
                dict(event='gpu_kernel',pid=22,context=1,stream=2,correlation=7,
                     start_ns=25,end_ns=29,name='other-process'),
            ]))
            summary,schedule=audit(root)
            self.assertEqual([r.get('name','copy') for r in schedule],
                             ['first','copy','other-process','second'])
            self.assertEqual([r['driver_api'][0]['callback'] for r in schedule if r['driver_api']],
                             [42,99,42])
            self.assertEqual(schedule[0]['stream_view'],schedule[3]['stream_view'])
            self.assertEqual(len({r['stream_view'] for r in schedule}),3)
            self.assertEqual(summary['correlation'],dict(matched=3,missing=1))
            self.assertEqual(summary['graph_kernels'],2)
            self.assertEqual(summary['modules'][0]['bytes'],len(binary))
            self.assertEqual(summary['issues'],dict(module_not_saved=1,activity_records_dropped=3,
                launch_parameter_abi_unresolved=1,launch_extra_buffer_unrecorded=1,
                invalid_gpu_timestamp=1,malformed_record=1))
            self.assertFalse(summary['completeness_established'])
            self.assertTrue(all(r['phase'] is None for r in schedule))
            empty,_=audit(root/'missing')
            self.assertEqual(empty['issues'],dict(no_observer_files=1,no_gpu_kernels=1))
            with (root/'cupti-11.jsonl').open('a') as f:
                f.write(json.dumps(dict(event='callback_api',pid=11,correlation=99,
                    start_ns=2,end_ns=3,timestamp_status=0))+'\n')
            linked,observed=audit(root)
            self.assertEqual(linked['correlation'],dict(matched=4))
            self.assertEqual(linked['api_sources'],dict(activity=3,callback=1))
            self.assertEqual(observed[1]['callback_api'][0]['correlation'],99)

    def test_capture_provenance_never_crosses_pid_or_guesses_a_module(self):
        from tools.capture_provenance import Provenance
        index=Provenance();lines={}
        def add(pid,event,**fields):
            lines[pid]=lines.get(pid,0)+1
            index.observe(dict(event=event,pid=pid,source=dict(file=str(pid),line=lines[pid]),**fields))
        for pid,module in [(11,42),(22,77)]:
            add(pid,'module',module_id=module,api_correlation=0,saved=1)
            add(pid,'module_bind',module='same-handle',module_id=module,loaded_modules=1)
            add(pid,'function_bind',module='same-handle',function=99)
            add(pid,'launch',correlation=7,function=99,name='original',parameters=[])
            add(pid,'graph_node',operation=13,node=100,node_status=0,api_correlation=7)
            add(pid,'graph_node',operation=20,node=200,original_node=100,node_status=0,original_status=0)
        self.assertEqual(index.resolve(11,200)['observed_module_ids'],[42])
        self.assertEqual(index.resolve(22,200)['observed_module_ids'],[77])
        self.assertEqual(index.resolve(11,200)['chain'],[200,100])
        # Kernel/function conversion shares the exact module-load API scope.
        add(11,'module',module_id=88,api_correlation=8,saved=1)
        add(11,'callback_api',correlation=8,start_ns=1,end_ns=2)
        add(11,'kernel_function',kernel=555,function=333)
        add(11,'launch',correlation=9,function=555,name='other',parameters=[])
        add(11,'graph_node',operation=13,node=300,node_status=0,api_correlation=9)
        self.assertEqual(index.resolve(11,300)['observed_module_ids'],[88])
        # Conflicting observations remain ambiguous, with no first-match rule.
        add(11,'module_bind',module='same-handle',module_id=43,loaded_modules=1)
        add(11,'launch',correlation=10,function=99,name='ambiguous',parameters=[])
        add(11,'graph_node',operation=13,node=301,node_status=0,api_correlation=10)
        self.assertEqual(index.resolve(11,301)['observed_module_ids'],[42,43])
        add(11,'module_bind',module='same-handle',module_id=0,loaded_modules=2)
        add(11,'launch',correlation=11,function=99,name='unknown',parameters=[])
        add(11,'graph_node',operation=13,node=302,node_status=0,api_correlation=11)
        self.assertEqual(index.resolve(11,302)['observed_module_ids'],[])
        self.assertEqual(index.resolve(11,200)['observed_module_ids'],[42])
        self.assertEqual(index.resolve(11,300)['launch']['parameters'],[])
        add(11,'graph_node',operation=20,node=400,original_node=500,node_status=0,original_status=0)
        add(11,'graph_node',operation=20,node=500,original_node=400,node_status=0,original_status=0)
        self.assertEqual(index.resolve(11,400)['status'],'clone_cycle')
        self.assertEqual(index.resolve(11,999)['status'],'missing_launch')

    def test_capture_provenance_freezes_bindings_before_unload_and_handle_reuse(self):
        from tools.capture_provenance import Provenance
        index=Provenance();number=0
        def add(event,**fields):
            nonlocal number
            number+=1
            index.observe(dict(event=event,pid=11,source=dict(file='cupti-11.jsonl',line=number),**fields))
        def launch(correlation,node,function=99):
            add('launch',correlation=correlation,function=function,name='original',parameters=[])
            add('graph_node',operation=13,node=node,node_status=0,api_correlation=correlation)
        add('module_bind',module='reused-module',module_id=35,loaded_modules=1)
        add('function_bind',module='reused-module',function=99,module_id=35,abi_bound=1)
        add('kernel_function',kernel=555,function=99)
        launch(7,100);launch(8,101,555)
        add('module_unload',module_id=35)
        launch(9,102);launch(10,103,555)
        self.assertEqual(index.resolve(11,102)['observed_module_ids'],[])
        self.assertEqual(index.resolve(11,103)['observed_module_ids'],[])
        add('module_bind',module='reused-module',module_id=59,loaded_modules=1)
        add('function_bind',module='reused-module',function=99,module_id=59,abi_bound=1)
        launch(11,104)
        self.assertEqual(index.resolve(11,104)['observed_module_ids'],[59])
        # The earlier graph's origin keeps the module at its original launch,
        # including when reached via a converted CUkernel handle.
        self.assertEqual(index.resolve(11,100)['observed_module_ids'],[35])
        self.assertEqual(index.resolve(11,101)['observed_module_ids'],[35])
        # An explicit new CUfunction binding is authoritative even for older
        # captures whose corresponding unload notification was unavailable.
        add('function_bind',module='other-module',function=99,module_id=63,abi_bound=1)
        launch(12,105)
        self.assertEqual(index.resolve(11,105)['observed_module_ids'],[63])
        self.assertEqual(index.resolve(11,104)['observed_module_ids'],[59])
        # A module can lazy-load after API ENTER; only its own matching EXIT
        # may complete that launch's evidence snapshot.
        launch(13,106,333)
        add('module',module_id=88,api_correlation=13,saved=1)
        add('callback_api',correlation=13,start_ns=1,end_ns=2)
        self.assertEqual(index.resolve(11,106)['observed_module_ids'],[88])
        add('function_bind',module='another-module',function=333,module_id=90,abi_bound=1)
        launch(14,107,333)
        self.assertEqual(index.resolve(11,107)['observed_module_ids'],[90])
        self.assertEqual(index.resolve(11,106)['observed_module_ids'],[88])

    def test_vllm_entry_library_checks_evidence_and_packs_no_argument_values(self):
        import copy
        from unittest.mock import patch
        from kernels.capture.image import entry_library
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);capture=root/'capture';capture.mkdir()
            # Host metadata fixture only: no GPU instructions or executable
            # kernel. ELF decoding is spied here; the next test uses originals.
            blob=b'\x7fELFhost metadata fixture, no GPU instructions'
            binary=capture/'module-11-42.cubin';binary.write_bytes(blob)
            layout=[[0,0,8]]
            launch=dict(pid=11,name='original-entry',grid=[1,1,1],block=[32,1,1],dynamic_shared=0,
                        function=99,parameters=[dict(index=0,offset=0,size=8,hex='0000000042000000')])
            kernel=dict(pid=11,name='original-entry',grid=[1,1,1],block=[32,1,1],dynamic_shared=0,
                arguments_match_observed_entry=True,
                provenance=dict(status='launch_observed',observed_module_ids=[42],launch=launch),
                loaded_module_candidates=[dict(module_id=42,file=str(binary),
                    parameter_layout=layout)])
            unknown=copy.deepcopy(kernel);unknown['arguments_match_observed_entry']=False
            data=dict(mutations=0,gaps=0,executions=[dict(pid=11,kernels=[kernel,copy.deepcopy(kernel),unknown])])
            report=root/'report.json';report.write_text(json.dumps(data))
            with patch.object(entry_library.inventory,'elf_sections',return_value=({'.text.original-entry':{}},[])), \
                 patch.object(entry_library.inventory,'parameter_layout',return_value=layout):
                manifest,evidence=entry_library.prepare(capture,report,root/'bank')
                self.assertEqual((evidence['entries'],evidence['accepted_launches'],evidence['excluded_launches']),(1,2,1))
                self.assertFalse(evidence['complete_schedule'])
                self.assertEqual((root/'bank/programs.bin').read_bytes(),blob)
                self.assertEqual(len(manifest['programs']),1)
                serialized=json.dumps(manifest)
                for forbidden in ('"parameters"','"hex"','"function"','"correlation"','0000000042000000'):
                    self.assertNotIn(forbidden,serialized)
                cases=[]
                def case(edit):
                    bad=copy.deepcopy(data);edit(bad);cases.append(bad)
                case(lambda d:d.update(mutations=1))
                case(lambda d:d.update(gaps=1))
                def selected(d):return d['executions'][0]['kernels'][0]
                case(lambda d:selected(d)['loaded_module_candidates'][0].update(file=str(root/'capture/module-11-43.cubin')))
                case(lambda d:selected(d)['loaded_module_candidates'][0].update(file=str(root/'outside.cubin')))
                case(lambda d:selected(d)['provenance'].update(observed_module_ids=[43]))
                case(lambda d:selected(d)['loaded_module_candidates'].append(copy.deepcopy(kernel['loaded_module_candidates'][0])))
                case(lambda d:selected(d)['provenance']['launch'].update(pid=22))
                case(lambda d:selected(d)['provenance']['launch'].update(grid=[2,1,1]))
                case(lambda d:selected(d)['provenance']['launch']['parameters'][0].update(size=4))
                case(lambda d:selected(d)['provenance']['launch']['parameters'][0].update(hex='x'*16))
                case(lambda d:selected(d)['provenance']['launch'].update(parameters=[]))
                for bad in cases:
                    report.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):entry_library.collect(capture,report)
                data['executions'][0]['kernels']=[unknown];report.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'No verified'):entry_library.collect(capture,report)

    def test_vllm_entry_library_preserves_all_actual_qualified_cubins(self):
        from kernels.capture.image.entry_library import prepare
        job=Path('/workspaces/modelos/references/qwen3-8b-entry-inputs')
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'bank'
            manifest,evidence=prepare(job/'kernel-capture',job/'provenance.json',output)
            self.assertEqual((evidence['accepted_launches'],evidence['excluded_launches'],evidence['entries']),(578,288,10))
            self.assertFalse(evidence['complete_schedule'])
            self.assertEqual(len(manifest['programs']),10)
            with (output/'programs.bin').open('rb') as payload:
                for entry in manifest['programs']:
                    payload.seek(entry['offset']);packed=payload.read(entry['bytes'])
                    self.assertEqual(packed,Path(entry['provenance']['source']).read_bytes())
                    self.assertNotIn('parameters',entry)

    def test_native_context_needs_paired_real_allocation_and_channel_records(self):
        import struct
        from kernels.capture import replay as compile_boot

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            left, right = root / "left", root / "right"
            pages = [0x400000000 + i * 4096 for i in range(16)]
            values = [
                2,
                1,
                2,
                3,
                4,
                7,
                0xCEC0,
                9,
                0x40000000,
                65536,
                *pages,
                0,
                1024,
                8192,
                0x40010000,
                4096,
                0x400010000,
                0x380000000000,
                65536,
                0xCAB5,
                10,
            ]
            self.assertEqual(len(values), 36)
            owner = [
                (0, struct.pack("<8Q", 1, 0x100000000, 2 << 30, 0x4000000000, 32 << 30, 11, 12, 7))
            ]

            def write(path, actual, allocated=True):
                rows = []
                if allocated:
                    rows.append((pages[0], 13, struct.pack("<4Q", 17 * 4096, 4096, 2, 0)))
                rows.append((0xFFFF000000000000, 6, struct.pack("<2Q", 65536, values[32])))
                rows.append((0, 42, struct.pack("<36Q", *actual)))
                path.write_bytes(
                    b"".join(
                        compile_boot.H.pack(i, 0, a, k, len(d)) + d
                        for i, (a, k, d) in enumerate(rows, 1)
                    )
                )

            write(left, values)
            write(right, values)
            context = compile_boot.native_context(left, right, owner, True)
            self.assertEqual(context["arena_pages"], pages)
            self.assertEqual((context["channel"], context["fifo_entries"]), (7, 1024))
            for peer, owners, full in [
                (None, owner, True),
                (right, [], True),
                (right, owner, False),
            ]:
                with self.assertRaises(ValueError):
                    compile_boot.native_context(left, peer, owners, full)
            for field, bad in [
                (0, 1),
                (1, 0),
                (5, 8),
                (6, 0xCFC0),
                (7, 1 << 32),
                (8, 1 << 40),
                (9, 4096),
                (10, 0x900000000),
                (11, pages[0]),
                (26, 4096),
                (27, 512),
                (28, 4096),
                (29, 0),
                (30, 8192),
                (31, pages[0]),
                (32, 0),
                (33, 4096),
                (34, 0),
                (35, 7),
            ]:
                broken = list(values)
                broken[field] = bad
                write(left, broken)
                write(right, broken)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    compile_boot.native_context(left, right, owner, True)
            write(left, values, allocated=False)
            write(right, values, allocated=False)
            with self.assertRaises(ValueError):
                compile_boot.native_context(left, right, owner, True)
            write(left, values)
            write(right, values)
            changed = list(values)
            changed[7] += 1
            write(right, changed)
            with self.assertRaises(ValueError):
                compile_boot.native_context(left, right, owner, True)

    def test_model_image_keeps_storage_aliases_and_strided_view_bounds(self):
        from types import SimpleNamespace
        from kernels.capture.image.model import describe, tensor_view

        class Tensor:
            device = SimpleNamespace(type="cuda")
            dtype = "torch.bfloat16"
            shape = (2, 3)
            address, base, capacity, strides = 0x1010, 0x1000, 1024, (4, 1)

            def stride(self):
                return self.strides

            def element_size(self):
                return 2

            def data_ptr(self):
                return self.address

            def untyped_storage(self):
                return SimpleNamespace(data_ptr=lambda: self.base, nbytes=lambda: self.capacity)

        tensor = Tensor()
        view = tensor_view(tensor)
        self.assertEqual((view["bytes"], view["span_bytes"]), (12, 14))
        self.assertEqual(view["storage_offset_bytes"], 16)
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(to_dict=lambda: {"hidden_size": 3})
            ),
            model=SimpleNamespace(
                named_parameters=lambda **kw: [
                    ("embedding.weight", tensor),
                    ("lm_head.weight", tensor),
                ],
                named_buffers=lambda **kw: [("rope", tensor)],
            ),
            token_to_kv_pool_allocator=SimpleNamespace(
                get_kvcache=lambda: SimpleNamespace(k_buffer=[tensor], v_buffer=[tensor])
            ),
        )
        image = describe(runner)
        self.assertEqual(
            set(image["views"]), {"embedding.weight", "lm_head.weight", "rope", "kv.0.k", "kv.0.v"}
        )
        self.assertEqual(image["views"]["embedding.weight"], image["views"]["lm_head.weight"])
        self.assertEqual(image["views"]["rope"]["role"], "constant")
        self.assertEqual(image["views"]["kv.0.k"]["role"], "kv")
        self.assertNotIn("nodes", image)
        self.assertNotIn("free_ranges", image)
        for attribute, value in [("capacity", 28), ("address", 0x0FF0), ("strides", (-1, 1))]:
            invalid = Tensor()
            setattr(invalid, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(ValueError):
                tensor_view(invalid)
        tensor.capacity = 28
        with self.assertRaises(ValueError):
            describe(runner)

    def test_bringup_observations_do_not_become_historical_pending_waits(self):
        import struct
        from kernels.capture import replay as compile_boot

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tape, plan = root / "tape", root / "plan"
            samples = [
                (0xB81010, 0),
                (0xB81010, 0x8008000),
                (0x10FD40, 0),
                (0x10FD40, 0x7F5E0),
                (0xB830B0, 0x80000000),
                (0xB830B0, 0),
            ]
            with tape.open("wb") as stream:
                for i, (address, value) in enumerate(samples, 1):
                    stream.write(compile_boot.H.pack(i, 0, address, 3, 4))
                    stream.write(struct.pack("<I", value))
                stream.write(compile_boot.H.pack(7, 0, 0, 2, 32))
                stream.write(bytes(32))
            compile_boot.compile(tape, plan, literal_reads=True)
            operations = []
            with plan.open("rb") as stream:
                while header := stream.read(compile_boot.OPERATION.size):
                    kind, size, address, value = compile_boot.OPERATION.unpack(header)
                    stream.read(size)
                    operations.append((kind, address, value))
            self.assertEqual([(a, v) for k, a, v in operations if k == 2], [(0xB830B0, 0)])
            self.assertEqual([a for k, a, v in operations if k == 17], [a for a, v in samples])

    def test_completed_small_snapshot_is_retired_without_touching_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store, job_dir = root / "snapshot", root / "job"
            store.mkdir()
            job_dir.mkdir()
            (store / "owner.json").write_text(json.dumps(dict(job=str(job_dir))))
            (store / "input.raw").write_bytes(b"input smaller than the old 10 GiB threshold")
            (job_dir / "done.json").write_text('{"pass_":true}')
            with self.assertRaisesRegex(ValueError, "not owned"):
                artifacts.cleanup(store, root / "foreign")
            self.assertTrue((store / "input.raw").exists())
            receipt = artifacts.cleanup(store, job_dir)
            self.assertGreater(receipt["bytes"], 0)
            self.assertFalse(store.exists())
            self.assertEqual(receipt["job"], str(job_dir))
            self.assertEqual((job_dir / "done.json").read_text(), '{"pass_":true}')

    def test_offload_source_reference_and_snapshot(self):
        from eval.strata import oracle

        good = dict(
            text="prompt",
            input_ids=list(range(128)),
            output_ids=list(range(128)),
            output_text="output",
        )
        oracle.validate_reference(good)
        for field, value in [
            ("output_ids", [1] * 127),
            ("input_ids", [True] * 128),
            ("output_text", None),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                oracle.validate_reference(dict(good, **{field: value}))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "bundle"
            source.mkdir()
            (source / "worker").write_bytes(b"original-worker")
            disk = root / "pack.raw"
            disk.write_bytes(b"original-pack")
            storage = root / "owned"
            storage.mkdir()
            config = dict(bundle=str(source), disk=str(disk))
            # The source producer owns these immutable paths; admission references them.
            with patch.object(Path, "is_relative_to", return_value=True):
                frozen = oracle.freeze(config, storage)
            self.assertEqual(Path(frozen["disk"]), disk)
            self.assertEqual(Path(frozen["bundle"]), source)
            disk.unlink()
            # freeze records producer-owned paths; execution reports missing inputs.
            missing = oracle.freeze(config, root / "other")
            self.assertEqual(Path(missing["disk"]), disk)
            self.assertFalse(disk.exists())

    def test_source_oracle_producer_config_enters_canonical_submission(self):
        from eval.strata import oracle

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "bundle"
            bundle.mkdir()
            (bundle / "worker").write_bytes(b"original-worker")
            disk = root / "pack.raw"
            disk.write_bytes(b"original-pack")
            manifest = dict(bundle=str(bundle), disk=str(disk))
            config = root / "source.json"
            with patch.object(oracle, "prepare", return_value=manifest):
                oracle.main(["--output", str(bundle), "--disk", str(disk), "--config", str(config)])
            self.assertEqual(json.loads(config.read_text()), dict(offload_oracle=manifest))
            build = root / "build"
            (build / "client").mkdir(parents=True)
            for name in ["kernel", "oracle", "disk", "client/loadgen"]:
                (build / name).write_bytes(b"fixture")
            (build / "build-done.json").write_text(
                json.dumps(
                    dict(
                        pass_=True,
                        kernel=str(build / "kernel"),
                        oracle=str(build / "oracle"),
                        disk=str(build / "disk"),
                    )
                )
            )
            base = root / "jobs"
            output = base / "source"
            # Actual producer configuration, canonical submission, input copies
            # and frozen source dispatch; only the VM child is not launched.
            with (
                patch.object(job, "BASE", base),
                patch.object(job, "STOP", root / "no-recovery-marker"),
                patch.object(job, "DISK_BASE", root / "owned"),
                patch.object(Path, "is_relative_to", return_value=True),
                patch.object(job.subprocess, "call", return_value=0),
                patch(
                    "kernels.capture.image.esp.prepare", side_effect=lambda kernel, output, image: image
                ) as boot_media,
            ):
                self.assertEqual(
                    job.prepare_submission(
                        output, "gpu", wait=True, build_dir=build, config=config
                    ),
                    0,
                )
            inputs = json.loads((output / "inputs.json").read_text())
            # A gpu config holding only offload_oracle runs the Strata
            # reference without a ModelOS Image (231a645c): no boot media.
            boot_media.assert_not_called()
            self.assertFalse(inputs["build"] or inputs["uefi"] or inputs["nvme"])
            self.assertNotIn("capabilities", inputs)
            self.assertIn("eval/strata/oracle.py", inputs["source_files"])
            self.assertEqual(Path(inputs["offload_oracle"]["disk"]).read_bytes(), b"original-pack")
            marker = root / "recovery"
            marker.write_text("prior observed health failure")
            with (
                patch.object(job, "BASE", base),
                patch.object(job, "DISK_BASE", root / "owned"),
                patch.object(job, "STOP", marker),
                patch.object(oracle, "freeze") as source_freeze,
            ):
                blocked = base / "blocked"
                self.assertEqual(
                    job.prepare_submission(
                        blocked, "gpu", wait=True, build_dir=build, config=config
                    ),
                    1,
                )
                source_freeze.assert_not_called()
            failure = json.loads((blocked / "done.json").read_text())
            self.assertIn("existing GPU recovery marker", failure["error"])
            self.assertEqual(marker.read_text(), "prior observed health failure")

    def test_offload_source_prevented_health_is_not_observed_failure(self):
        from eval.strata import oracle
        from eval.guest import SetupError

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            real_open = Path.open
            marker = base / "recovery"
            for existing in [True, False]:
                root = base / str(existing)
                root.mkdir()
                if existing:
                    marker.write_text("prior observed health failure")
                else:
                    marker.unlink()
                config = dict(bundle=str(base), disk=str(base / "disk"))
                with (
                    # This is a host-only prevented-launch fixture. Its real
                    # file lock must be private, so unit never waits behind
                    # or reserves an actual GPU guest.
                    patch.object(
                        Path,
                        "open",
                        lambda path, *args, **kwargs: real_open(
                            base / "fixture.lock" if str(path) == "/workspaces/gpu.lock" else path,
                            *args,
                            **kwargs,
                        ),
                    ),
                    patch.object(oracle, "STOP", marker),
                    patch.object(oracle, "vendor", return_value=0x10DE),
                    patch.object(
                        oracle, "launch", side_effect=SetupError("prevented source launch")
                    ),
                    patch.object(
                        health, "health", side_effect=SetupError("prevented health launch")
                    ) as witness,
                ):
                    with self.assertRaises(SetupError):
                        oracle.execute(root, config)
                row = json.loads((root / "offload-source/done.json").read_text())
                self.assertFalse(row["pass_"])
                self.assertIn("health_not_run", row)
                self.assertNotIn("health_error", row)
                if existing:
                    witness.assert_not_called()
                    self.assertEqual(marker.read_text(), "prior observed health failure")
                else:
                    witness.assert_called_once()
                    self.assertFalse(marker.exists())

    def test_health_guest_reports_setup_and_cuda_errors_from_real_python(self):
        scripts = [
            ("import builtins\noriginal_import = builtins.__import__\n"
             "def import_module(name, *args, **kwargs):\n"
             "    if name == 'torch': raise ModuleNotFoundError('missing torch')\n"
             "    return original_import(name, *args, **kwargs)\n"
             "builtins.__import__ = import_module\n", "setup", False),
            ("import sys, types\nmodule = types.ModuleType('torch')\n"
             "def failed_cuda(*args, **kwargs): raise RuntimeError('CUDA call failed')\n"
             "module.full = failed_cuda\nsys.modules['torch'] = module\n", "cuda", True),
        ]
        for prefix, stage, entered in scripts:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                captured = []
                def capture(run, script, *args, **kwargs):
                    captured.append(script)
                    raise health.HealthSetupError("host script inspection")
                with patch.object(health, "initrd", side_effect=capture):
                    with self.assertRaises(health.HealthSetupError):
                        health.health(root)
                python = captured[0].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
                child = subprocess.run([sys.executable, "-I", "-c", prefix + python],
                                       capture_output=True, text=True)
                self.assertNotEqual(child.returncode, 0)
                outcome = json.loads((root / "health/health.json").read_text())
                self.assertEqual(outcome["stage"], stage)
                self.assertFalse(outcome["pass_"])
                self.assertEqual((root / "health/cuda-started").exists(), entered)
                self.assertIn("Error", outcome["error"])

    def test_job_health_setup_errors_do_not_block_the_gpu_queue(self):
        scenarios = [
            (health.HealthSetupError("driver inputs unavailable"), 0x10DE, False),
            (ModuleNotFoundError("health script dependency"), 0x10DE, False),
            (health.HealthFailure("CUDA operation failed"), 0x10DE, True),
            (RuntimeError("health witness unreadable"), 0xFFFF, True),
        ]
        for error, device, blocked in scenarios:
            with self.subTest(error=error, vendor=device), tempfile.TemporaryDirectory() as temp:
                base = Path(temp)
                root = base / "job"
                root.mkdir()
                for name in ("disk", "oracle.json", "loadgen", "bzImage"):
                    (root / name).write_bytes(b"input")
                (root / "inputs.json").write_text(json.dumps(dict(
                    suite="gpu", boundary="host controller failure classification",
                    build=dict(disk=str(root / "disk")),
                )))
                marker = base / "recovery"

                class Child:
                    def __init__(self, command):
                        guest = Path(command[command.index("guest") + 1])
                        guest.mkdir()
                        self.code = int(guest.name != "cpu")
                        (guest / "done.json").write_text(json.dumps(dict(
                            pass_=not self.code, vendor_after="0x10de", error="workload failed")))
                    def __enter__(self):
                        return self
                    def __exit__(self, *args):
                        return False
                    def wait(self):
                        return self.code

                with (
                    patch.object(job, "BASE", base),
                    patch.object(job, "STOP", marker),
                    patch.object(job, "record", side_effect=lambda *a, **k: dict(pass_=False, **k)),
                    patch.object(job.subprocess, "Popen", side_effect=Child),
                    patch.object(job, "vendor", return_value=device),
                    patch.object(health, "health", side_effect=error),
                ):
                    self.assertEqual(job.run(root), 1)
                row = json.loads((root / "done.json").read_text())
                self.assertEqual(marker.exists(), blocked)
                self.assertIn("health_not_run" if isinstance(error, health.HealthSetupError) else "health_error", row)
                self.assertIn("workload failed", row["error"])

    def test_native_protocol(self):
        def stream(reason="length", coalesced=False, done=True, changed=False, ahead=False, extra_terminal=False):
            rows = []
            for n in [3] if coalesced else [1, 2, 3]:
                tokens = list(range(n + int(ahead and n < 3 or extra_terminal and n == 3)))
                if changed and n == 3:
                    tokens[0] = 9
                rows.append(
                    b"data: "
                    + json.dumps(
                        dict(
                            index=0,
                            text="x" * n,
                            output_ids=tokens,
                            meta_info=dict(
                                completion_tokens=n,
                                finish_reason={"type": reason} if n == 3 else None,
                            ),
                        )
                    ).encode()
                )
            return rows + ([b"data: [DONE]"] if done else [])

        self.assertEqual(boundary.parse_stream(stream(), 1, 3, "sglang")[0], [[0, 1, 2]])
        self.assertEqual(boundary.parse_stream(stream(ahead=True), 1, 3, "sglang")[0], [[0, 1, 2]])
        for variant in [
            stream(reason="abort"),
            stream(coalesced=True),
            stream(done=False),
            stream(changed=True),
            stream(ahead=True, changed=True),
            stream(extra_terminal=True),
        ]:
            with self.subTest(stream=variant):
                ids, texts, counts, available = boundary.parse_stream(variant, 1, 3, "sglang")
                self.assertEqual(counts, [3])
                self.assertEqual(texts, ["xxx"])
                self.assertTrue(available)
                self.assertEqual(ids[0][0], 9 if b'"output_ids": [9' in variant[-2 if variant[-1] == b"data: [DONE]" else -1] else 0)

    def test_owner_trace_does_not_trust_exit_status(self):
        good = dict(
            requests=2,
            complete=2,
            exact_streams=2,
            failed_or_short=0,
            mismatched_complete_streams=0,
            exact_gate_unavailable=0,
            dispatch_qualified=True,
            per_token_sse_qualified=True,
        )
        gates.require_owner_trace(good)
        with self.assertRaises(AssertionError):
            gates.require_owner_trace(dict(good,complete=0))
        for key,value in [("exact_streams",0),("dispatch_qualified",False),("per_token_sse_qualified",False)]:
            self.assertTrue(gates.require_owner_trace(dict(good,**{key:value}))["pass_"])
        unknown = gates.require_owner_trace(dict(good, exact_gate_unavailable=2))
        self.assertTrue(unknown["pass_"])
        self.assertIsNone(unknown["mismatch_rate_complete"])
        self.assertIsNone(unknown["mismatch_rate_offered"])
        self.assertEqual(unknown["comparison_unavailable_count"],2)
        comparison = object.__new__(gates.Oracle).check([1,2],"a",[1,9],"b")
        self.assertEqual(comparison["token_mismatch_rate"],0.5)
        self.assertTrue(comparison["text_mismatch"])

    def test_gpu_replay_submission_uses_perf_queue(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config=root/"config.json"
            for key,value in [("scene",dict(model="model")),("replay","trace.jsonl"),("replays",["trace.jsonl"]),("closed_shapes",["128/128"]),("open_rates",[192]),("component_shapes",[["64/1",1]]),("component_profiles",True),("open_config","load.json")]:
                config.write_text(json.dumps({key:value}))
                # Stop before any build copy or VM; observe the actual selected suite.
                with patch.object(job,"BASE",root),patch.object(job,"record",side_effect=RuntimeError("selected suite")) as record:
                    with self.assertRaisesRegex(RuntimeError,"selected suite"):
                        job.prepare_submission(root/key,"gpu",config=config)
                self.assertEqual(record.call_args.args[0],"gpu" if key=="open_config" else "perf")

    def test_replay_runs_once_with_unavailable_references_and_reports_cadence(self):
        from types import SimpleNamespace
        from eval import arrivals as replay
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/"trace.jsonl"
            cases=[dict(case_id=str(i),model_id="model",text="x\u2028y\u0085z",input_tokens=1,output_tokens=1,shape="1/1",arrival_ns=i,references={}) for i in range(2)]
            source.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in cases))
            calls=[];flushes=[]
            def run(command,**kwargs):
                config=json.loads(Path(command[1]).read_text());calls.append(config)
                with Path(config["replay"]).open() as stream:
                    observed=[json.loads(line) for line in stream]
                self.assertEqual([row["arrival_ns"] for row in observed],[0,1])
                self.assertEqual([row["text"] for row in observed],[row["text"] for row in cases])
                self.assertTrue(all(row["references"]=={} for row in observed))
                Path(config["output"]).write_text(json.dumps(dict(requests=2,complete=2,mismatched_complete_streams=0,exact_gate_unavailable=2,dispatch_qualified=False,per_token_sse_qualified=False)))
            tokenizer=SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _:SimpleNamespace(encode=lambda *a,**k:SimpleNamespace(ids=[1]))))
            harness=SimpleNamespace(_flush_cache_with_retry=lambda *args:flushes.append(args))
            config=dict(engine="modelos",replay=str(source),tokenizer_file="unused")
            activation=dict(base="http://example",served_model="model",launcher="launcher",qemu_pids=[])
            with patch.dict(sys.modules,{"tokenizers":tokenizer}),patch.object(replay.subprocess,"run",side_effect=run):
                outcome=replay.run(root,config,activation,harness=harness)
            self.assertTrue(outcome["pass_"])
            self.assertEqual(len(calls),1)
            self.assertEqual(len(flushes),1)
            self.assertIsNone(outcome["replays"][0]["gate_policy"]["mismatch_rate_complete"])
            self.assertFalse(outcome["replays"][0]["per_token_sse_qualified"])

    def test_untimed_original_worker_requires_final_complete_output(self):
        replies = []
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body)
                data = json.dumps(replies.pop(0)).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        case = dict(case_id="oracle", text="prompt", output_tokens=3)
        native = dict(
            text="final",
            output_ids=[8, 9, 10],
            meta_info=dict(completion_tokens=3, finish_reason=dict(type="length")),
        )
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            replies.append(native)
            ref = boundary.original_worker(base, case, backend="sglang", model_name="worker")
            self.assertEqual(ref["output_ids"], [8, 9, 10])
            self.assertEqual(ref["output_text"], "final")
            self.assertFalse(seen[-1]["stream"])
            self.assertEqual(seen[-1]["text"], "prompt")
            self.assertTrue(seen[-1]["sampling_params"]["ignore_eos"])
            for tokens, chat in ((True, False), (False, False), (True, True), (False, True)):
                replies.append(dict(choices=[dict(**(dict(message=dict(content=None)) if chat else dict(text="final")), token_ids=[8, 9, 10], finish_reason="length")], usage=dict(completion_tokens=3)))
                ref = boundary.original_worker(
                    base, case, backend="vllm", model_name="worker", token_ids=tokens, endpoint_override="/v1/chat/completions" if chat else None
                )
                self.assertEqual("output_ids" in ref, tokens)
                self.assertFalse(seen[-1]["stream"])
                self.assertEqual(seen[-1]["messages"] if chat else seen[-1]["prompt"], [dict(role="user", content="prompt")] if chat else "prompt")
                self.assertEqual(ref["output_text"], "" if chat else "final")
            for bad in [
                dict(native, output_ids=[8]),
                dict(
                    native, meta_info=dict(completion_tokens=2, finish_reason=dict(type="length"))
                ),
                dict(native, meta_info=dict(completion_tokens=3, finish_reason=dict(type="abort"))),
            ]:
                replies.append(bad)
                with self.assertRaises(ValueError):
                    boundary.original_worker(base, case, backend="sglang", model_name="worker")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_real_canonical_readiness(self):
        paths = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                paths.append(self.path)
                body = json.dumps(
                    {"internal_states": []} if self.path == "/server_info" else {}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            for engine in ("modelos", "modelos-control"):
                self.assertEqual(
                    perf.served_model(base, dict(engine=engine, served_model="pinned")), "pinned"
                )
            self.assertEqual(paths, ["/server_info", "/server_info"])
            with self.assertRaises(ValueError):
                perf.served_model(base, dict(engine="modelos"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_foreign_large_disk_survives_failed_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "jobs"
            base.mkdir()
            (base / "b").mkdir()
            disks = root / "disks"
            foreign = disks / "same/image.raw"
            foreign.parent.mkdir(parents=True)
            with foreign.open("wb") as out:
                out.truncate(11 * (1 << 30))
            build = root / "build"
            (build / "client").mkdir(parents=True)
            for name in ["kernel", "oracle", "disk", "client/loadgen"]:
                (build / name).write_text("fixture")
            (build / "build-done.json").write_text(
                json.dumps(
                    dict(
                        pass_=True,
                        kernel=str(build / "kernel"),
                        oracle=str(build / "oracle"),
                        disk=str(build / "disk"),
                    )
                )
            )
            with (
                patch.dict(os.environ, {"MODELOS_SOURCE_COMMIT": "a" * 40}),
                patch.object(job, "BASE", base),
                patch.object(job, "DISK_BASE", disks),
                patch.object(job, "snapshot_file", side_effect=RuntimeError("copy failure")),
            ):
                self.assertEqual(job.prepare_submission(base / "b/same", "cpu", build_dir=build), 1)
            self.assertTrue(foreign.exists())
            self.assertEqual(foreign.stat().st_size, 11 * (1 << 30))

    def test_stock_and_health_do_not_write_shared_hardlinks(self):
        for adapter in ["stock", "health"]:
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                original = root / "original"
                original.mkdir()
                modules = root / "modules"
                modules.mkdir()
                (original / "init").write_text(
                    "ip link set lo up\ninsmod /drm.ko\necho PERF_DRIVER_READY\n"
                )
                for name in ["failover", "net_failover", "virtio_net"]:
                    (original / (name + ".ko")).write_bytes(b"shared")
                    (modules / (name + ".ko.xz")).write_bytes(lzma.compress(b"new"))
                output = root / "job"
                output.mkdir()
                if adapter == "stock":
                    # The stock guest mirrors its roots under the workspace into
                    # the local timing tree; keep both inside this test's root.
                    with (
                        patch.object(stock, "INIT", original),
                        patch.object(stock, "MODULES", modules),
                        patch.object(stock.subprocess, "run"),
                        patch.dict(stock.paths, {"workspace": root, "local_timing": root / "timing",
                                                 "stock_root": original}),
                    ):
                        stock.prepare(output)
                else:
                    module_root = root / "os/usr/lib/modules"
                    module_root.mkdir(parents=True)
                    for path in modules.iterdir():
                        (module_root / path.name).write_bytes(path.read_bytes())
                    with (
                        patch.object(health, "INIT", original),
                        patch.object(health, "ROOT", root / "os"),
                        patch.object(health.subprocess, "run"),
                    ):
                        health.initrd(output, "true", ["failover", "net_failover", "virtio_net"])
                for name in ["failover", "net_failover", "virtio_net"]:
                    self.assertEqual((original / (name + ".ko")).read_bytes(), b"shared")
                    self.assertEqual((output / "init-root" / (name + ".ko")).read_bytes(), b"new")

    def test_export_identity_and_missing_identity_envelope(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            root = Path(temp)
            (root / "EXPORT-MANIFEST.json").write_text(json.dumps(dict(commit="a" * 40)))
            self.assertEqual(
                result.source_identity(root), dict(commit="a" * 40, source="export-manifest")
            )
            with patch.object(
                result, "source_identity", side_effect=ValueError("missing identity")
            ):
                row = result.record("unit")
            result.save(root / "result.json", row)
            self.assertFalse(row["pass_"])
            self.assertIn("setup_error", json.loads((root / "result.json").read_text()))

    def test_frozen_inputs_and_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = root / "store"
            store.mkdir()
            env = root / "environment"
            (env / "bin").mkdir(parents=True)
            python = env / "bin/python"
            python.write_text("interpreter fixture")
            corpus = root / "corpus"
            corpus.write_text("original")
            disk = root / "disk"
            disk.write_text("original disk")
            kernel = root / "kernel"
            kernel.write_text("original kernel")
            replay = root / "replay.jsonl"
            replay.write_text("frozen replay")
            tokenizer = root / "tokenizer.json"
            tokenizer.write_text("frozen tokenizer")
            config = dict(
                corpus=str(corpus),
                replays=[str(replay)],
                tokenizer_file=str(tokenizer),
                disk=str(disk),
                client_environment=str(env),
                python=str(python),
                payload=["qemu", "-kernel", str(kernel)],
                lifecycle=dict(models=[dict(path=str(env)), dict(path=str(env), corpus=str(corpus))]),
            )
            frozen = artifacts.freeze_perf(config, store, root / "job")
            self.assertEqual([m.get('corpus') for m in frozen['lifecycle']['models']], [None, frozen['corpus']])
            corpus.write_text("changed")
            disk.write_text("changed")
            kernel.write_text("changed")
            replay.write_text("changed")
            tokenizer.write_text("changed")
            artifacts.verify(frozen)
            self.assertEqual(Path(frozen["corpus"]).read_text(), "original")
            self.assertEqual(Path(frozen["disk"]).read_text(), "original disk")
            self.assertEqual(Path(frozen["payload"][2]).read_text(), "original kernel")
            self.assertEqual(Path(frozen["replays"][0]).read_text(), "frozen replay")
            self.assertEqual(Path(frozen["tokenizer_file"]).read_text(), "frozen tokenizer")

    def test_client_group_reaps_orphaned_generator(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "pid"
            script = "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']);open(sys.argv[1],'w').write(str(p.pid));time.sleep(120)"
            with client_group([sys.executable, "-c", script, str(marker)]):
                import time

                deadline = time.monotonic() + 5
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                pid = int(marker.read_text())
            self.assertFalse(Path(f"/proc/{pid}").exists())

    def test_placement_cycle_uses_the_running_guest_exact_gate(self):
        import importlib
        from types import SimpleNamespace
        from unittest.mock import Mock

        native = importlib.import_module("eval.native")
        ready = dict(
            models=[dict(state="ready",default_instance=1)], admission_open=True, drained=False,
            live=0, queued=0, running=0, bytes=dict(ram=[0, 128], vram=[12288, 256]),
        )
        retained = dict(
            ready, models=[dict(state="retained",default_instance=1)], admission_open=False, drained=True,
            bytes=dict(ram=[8192, 128], vram=[0, 256]),
        )
        storage=dict(owner=1,weights_ram_bytes=0,weights_vram_bytes=8192,
                     working_tensor_ram_bytes=0,working_tensor_vram_bytes=4096,
                     kv_ram_bytes=0,kv_vram_bytes=256,frames_ram_bytes=0,frames_vram_bytes=4096,
                     kv_idle_vram_bytes=256,kv_reserved_va_bytes=4096)
        ready['instance_profiles']=[dict(instance=1,storage_status=0,storage=storage)]
        retained['instance_profiles']=[dict(instance=1,storage_status=0,storage={k:storage[k] if k in ('owner','kv_idle_vram_bytes','kv_reserved_va_bytes') else 8192 if k=='weights_ram_bytes' else 0 for k in storage})]
        responses = [ready, {}, retained, {}, ready]
        for mismatch in (False, True):
            with tempfile.TemporaryDirectory() as temporary, patch.object(
                job, "ORACLE", None
            ), patch("http.client.HTTPConnection") as http:
                connection = http.return_value
                connection.getresponse.side_effect = [
                    SimpleNamespace(status=200, read=lambda row=row: json.dumps(row).encode())
                    for row in responses
                ]
                exact = dict(exact_tokens=True, exact_text=True)
                request = Mock(side_effect=[exact, AssertionError("exact token/text gate")]
                               if mismatch else [exact, exact])
                directory = Path(temporary)
                if mismatch:
                    with self.assertRaisesRegex(AssertionError, "exact token/text gate"):
                        native.placement_cycle(SimpleNamespace(host="guest"), {}, directory, request)
                    self.assertFalse((directory / "placement-cycle.json").exists())
                else:
                    row = native.placement_cycle(SimpleNamespace(host="guest"), {}, directory, request)
                    self.assertEqual(row["tensor_bytes_moved_each_way"], 8192)
                    self.assertTrue(row["exact_before"]["exact_tokens"])
                    self.assertTrue(row["exact_after"]["exact_text"])
                self.assertEqual(request.call_count, 2)
                self.assertEqual(request.call_args_list[0].kwargs["observed_path"],
                                 directory / "placement-before-observed.json")
                self.assertEqual(request.call_args_list[1].kwargs["observed_path"],
                                 directory / "placement-after-observed.json")

    def test_placement_fences_complete_before_any_control_status_poll(self):
        import importlib
        from types import SimpleNamespace
        from unittest.mock import Mock
        native = importlib.import_module("eval.native")
        ready = dict(models=[dict(state="ready",default_instance=1)], admission_open=True, drained=False,
                     live=0, queued=0, running=0, bytes=dict(ram=[0, 128], vram=[12288, 256]))
        retained = dict(ready, models=[dict(state="retained",default_instance=1)], admission_open=False,
                        drained=True, bytes=dict(ram=[8192, 128], vram=[0, 256]))
        storage=dict(owner=1,weights_ram_bytes=0,weights_vram_bytes=8192,
                     working_tensor_ram_bytes=0,working_tensor_vram_bytes=4096,
                     kv_ram_bytes=0,kv_vram_bytes=256,frames_ram_bytes=0,frames_vram_bytes=4096,
                     kv_idle_vram_bytes=256,kv_reserved_va_bytes=4096)
        ready['instance_profiles']=[dict(instance=1,storage_status=0,storage=storage)]
        retained['instance_profiles']=[dict(instance=1,storage_status=0,storage={k:storage[k] if k in ('owner','kv_idle_vram_bytes','kv_reserved_va_bytes') else 8192 if k=='weights_ram_bytes' else 0 for k in storage})]
        for complete in (True, False):
            with tempfile.TemporaryDirectory() as temporary, patch("http.client.HTTPConnection") as http:
                directory = Path(temporary); log = directory / "eval-boot.log"
                log.write_text("old M5_NATIVE_PLACEMENT_PASS step=1 resident=0 "+chr(10))
                requests = []
                pending = []
                def send(method, path, **kwargs):
                    if method == "GET" and pending:
                        self.fail("status request attempted to advance an unfinished Step")
                    requests.append(path)
                    if path.endswith(("/park", "/load")):
                        pending.append(path)
                        if complete:
                            target = int(path.endswith("/load"))
                            with log.open("a") as stream:
                                stream.write("M5_NATIVE_PLACEMENT_PASS step=2 resident="+str(target)+" weights_tier="+str(target)+" private_kv=0 kv_tier=0 copy_fenced=1 mmu_fenced=1"+chr(10))
                            pending.clear()
                connection = http.return_value; connection.request.side_effect = send
                responses = [ready, {}, retained, {}, ready]
                connection.getresponse.side_effect = [SimpleNamespace(status=200, read=lambda row=row:json.dumps(row).encode()) for row in responses]
                exact = Mock(return_value=dict(exact_tokens=True, exact_text=True))
                vm = SimpleNamespace(host="guest", poll=lambda:1)
                if complete:
                    result = native.placement_cycle(vm, {}, directory, exact, autonomous=True)
                    self.assertTrue(result["autonomous_progress"])
                    self.assertEqual(exact.call_count, 2)
                else:
                    with self.assertRaisesRegex(AssertionError, "without control polling"):
                        native.placement_cycle(vm, {}, directory, exact, autonomous=True)
                    self.assertEqual(requests, ["/modelos/control/stats", "/modelos/control/park"])
                    self.assertFalse((directory / "placement-cycle.json").exists())

    def test_placement_steps_cannot_hide_serving_demotions_or_unfenced_work(self):
        import importlib
        native = importlib.import_module('eval.native')
        lines = [
            'M5_NATIVE_PLACEMENT_POST step=11 resident=0 empty_batch=1 owners=0 weights_tier=1',
            'M2_NATIVE_RELOCATE_PASS object=weights tier=0 bytes=8192 ticket=33 sampled_bytes=8192 guard_bytes=4096 copy_fenced=1 mmu_fenced=1 stable_va=4200000000 elapsed_ns=10',
            'M5_NATIVE_PLACEMENT_PASS step=11 resident=0 weights_tier=0 private_kv=0 kv_tier=0 copy_fenced=1 mmu_fenced=1',
            'M5_NATIVE_PLACEMENT_POST step=12 resident=1 empty_batch=1 owners=0 weights_tier=0',
            'M2_NATIVE_RELOCATE_PASS object=weights tier=1 bytes=8192 ticket=34 sampled_bytes=8192 guard_bytes=4096 copy_fenced=1 mmu_fenced=1 stable_va=4200000000 elapsed_ns=10',
            'M5_NATIVE_PLACEMENT_PASS step=12 resident=1 weights_tier=1 private_kv=0 kv_tier=0 copy_fenced=1 mmu_fenced=1',
        ]
        joined = chr(10).join(lines)
        self.assertEqual(native.placement_summary(joined)['parked_weight_tickets'], {33})
        self.assertEqual(native.placement_summary(lines[1])['parked_weight_tickets'], set())
        invalid = [lines[:-1], [lines[0], lines[2]], [lines[0], lines[0]],
                   [lines[0], 'M6_NATIVE_STEP_POST phase=1', *lines[1:]],
                   [lines[0], 'MODEL_GPU_BUCKET phase=0', *lines[1:]],
                   [*lines[:-1], lines[-1].replace('step=12', 'step=11')],
                   [lines[0].replace('owners=0', 'owners=1'), *lines[1:]],
                   [lines[0], lines[1].replace('tier=0', 'tier=1'), *lines[2:]]]
        for rows in invalid:
            with self.assertRaises(AssertionError):
                native.placement_summary(chr(10).join(rows))


    def test_private_placement_requires_every_owned_object_fence(self):
        import importlib
        check = importlib.import_module('eval.native').placement_summary
        post = 'M5_NATIVE_PLACEMENT_POST step=11 resident=0 empty_batch=1 owners=0 weights_tier=1'
        weight = 'M5_NATIVE_PLACEMENT_OBJECT step=11 object=weights bytes=8192 initial=1 stable_va=4200000000'
        program = 'M5_NATIVE_PLACEMENT_OBJECT step=11 object=embedding bytes=4096 initial=1 stable_va=4300000000'
        move_weight = 'M2_NATIVE_RELOCATE_PASS object=weights tier=0 bytes=8192 ticket=33 sampled_bytes=8192 guard_bytes=4096 copy_fenced=1 mmu_fenced=1 stable_va=4200000000 elapsed_ns=10'
        move_program = 'M5_NATIVE_RELOCATE_PASS object=embedding tier=0 bytes=4096 ticket=34 sampled_bytes=4096 guard_bytes=4096 copy_fenced=1 mmu_fenced=1 stable_va=4300000000 elapsed_ns=10'
        done = 'M5_NATIVE_PLACEMENT_PASS step=11 resident=0 weights_tier=0 private_kv=0 kv_tier=0 copy_fenced=1 mmu_fenced=1'
        lines = [post, weight, program, move_weight, move_program, done]
        record = check(chr(10).join(lines))['records'][0]
        self.assertEqual(set(record['moves']), {'weights', 'embedding'})
        self.assertEqual(record['moves']['embedding']['sampled_bytes'], 4096)
        bad = [lines[:4]+[done], [post, weight, program, move_weight, move_program, move_program, done],
               [move_program], [post, weight, weight, *lines[2:]],
               [post, weight, program, move_weight, move_program.replace('4300000000', '4400000000'), done],
               [post, weight, program, move_weight, move_program.replace('sampled_bytes=4096', 'sampled_bytes=8192'), done],
               [post, weight, program, move_weight, move_program.replace('ticket=34', 'ticket=33'), done],
               [post, weight, program.replace('step=11', 'step=12'), *lines[3:]]]
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(AssertionError):
                check(chr(10).join(rows))


if __name__ == "__main__":
    unittest.main()


class SourceExtentReaderReview(unittest.TestCase):
    def test_source_file_reads_cross_real_disk_extents_and_sparse_ranges(self):
        from kernels.capture.image.extents import ExtentReader
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'capture').mkdir()
            pack = root / 'pack.raw'
            pack.write_bytes(b'ABCD' + bytes(508) + b'WXYZ' + bytes(508))
            catalog = root / 'catalog.json'
            catalog.write_text(json.dumps({'files': {'/shard.gguf': {
                'bytes': 10, 'extents': [
                    {'offset': 0, 'bytes': 4, 'sector': 0},
                    {'offset': 4, 'bytes': 2, 'sector': (1 << 64) - 1},
                    {'offset': 6, 'bytes': 4, 'sector': 1},
                ]}}}))
            (root / 'capture/native-plan.json').write_text(json.dumps({
                'file_extents': str(catalog), 'files': {'7': {'path': '/model/shard.gguf'}}}))
            with ExtentReader(root, pack) as source:
                self.assertEqual(source.file_read(7, 2, 7), b'CD\0\0WXY')
                self.assertEqual(source.file_read(7, 10, 0), b'')
                with self.assertRaises(ValueError):
                    source.file_read(7, 9, 2)
                with self.assertRaises(ValueError):
                    source.file_read(7, -1, 1)
            pack.write_bytes(b'ABCD')
            with self.assertRaises(ValueError):
                ExtentReader(root, pack)
