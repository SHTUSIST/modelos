# SPDX-License-Identifier: MIT
"""Compatibility and packaging rules for the live replacement harness."""
import unittest

from eval.live import cold_reasons


class ColdChanges(unittest.TestCase):
    def test_dont_mix_old_firmware_state_with_new_decoders(self):
        self.assertEqual(cold_reasons(["os/engine/boot.rs", "os/gpu/rm.rs"]), [])
        for path in ("os/gpu/device/warm.rs", "os/image/activation/retention.rs",
                     "os/platform/handoff.rs", "os/platform/replace.rs", "os/gpu/bootstrap.rs",
                     "kernel/modelos.config", "os/gpu/page_tables/mmu.rs", "os/gpu/device.rs",
                     "os/boot/Kbuild", "kernel/role/idle.patch", "os/pci.rs", "os/gpu/access.rs",
                     "tools/arch/recipe.rs"):
            self.assertEqual(cold_reasons([path]), [path])
        self.assertEqual(len(cold_reasons([], flags_changed=True, disks_changed=True)), 2)


class WarmWriter(unittest.TestCase):
    def test_a_warm_link_keeps_the_cold_vmlinux(self):
        from pathlib import Path
        import tempfile
        from eval.live import warm_link
        with tempfile.TemporaryDirectory() as root:
            build = Path(root)
            elf, warm = build / "vmlinux", build / "warm.elf"
            elf.write_text("cold")
            with warm_link(build):
                self.assertFalse(elf.exists())
                elf.write_text("new")
            self.assertEqual((elf.read_text(), warm.read_text()), ("cold", "new"))
            with self.assertRaises(RuntimeError), warm_link(build):
                raise RuntimeError("link failed")
            self.assertEqual(elf.read_text(), "cold")
            # A build killed during its link left only the saved copy and a partial file.
            elf.replace(build / "vmlinux.cold")
            elf.write_text("partial")
            with warm_link(build):
                elf.write_text("newer")
            self.assertEqual((elf.read_text(), warm.read_text()), ("cold", "newer"))

    def test_serving_admits_one_warm_writer_and_keeps_disk_readers(self):
        from pathlib import Path
        import fcntl
        import tempfile
        from eval.live import serving, writer, artifact_write

        def exclusive_denied(path):
            with path.open("a") as stream, self.assertRaises(BlockingIOError):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with tempfile.TemporaryDirectory() as root:
            build = Path(root) / "build"
            build.mkdir()
            receipt = build / "warm-build.json"
            receipt.write_text("stale")
            frozen = ["build-done.json", "runtime-build.json", "disk", "loadgen"]
            for path in frozen:
                (build / path).write_text("frozen")
            with serving(build, Path(root)):
                exclusive_denied(Path(root) / "build.lock")
                exclusive_denied(Path(root) / ".image-use.lock")
                with writer(build, warm=True):
                    self.assertFalse(receipt.exists())
                    exclusive_denied(build / ".writer.lock")
                    with artifact_write(build):
                        exclusive_denied(build / ".build.lock")
            self.assertTrue(all((build / path).read_text() == "frozen" for path in frozen))
            with writer(build, warm=False), artifact_write(build):
                pass

    def test_compare_dirty_paths_on_both_sides(self):
        from eval.live import check_build
        for old, new in [(True, False), (False, True)]:
            for change in ("os/gpu/device/warm.rs", "os/memory/tier.rs", "os/server/http.rs"):
                frozen = dict(source={"commit": "HEAD"}, inputs=[], linux=None)
                common = dict(cargo_features=[], rustflags="", compiler="rustc")
                prior = dict(repo="HEAD", pass_=True, reuse_state=frozen,
                             runtime=dict(common, dirty_paths=[change] if old else []))
                flags = dict(common, dirty_paths=[change] if new else [])
                if "gpu" in change:
                    with self.assertRaisesRegex(ValueError, "Cold boot required"):
                        check_build(prior, frozen, flags)
                else:
                    self.assertEqual(check_build(prior, frozen, flags), "memory" not in change)

    def test_legacy_dirty_cold_build_is_never_assumed_clean(self):
        from eval.live import dirty
        for old in (" M os/platform/entry.rs\n", "R  os/gpu/channel.rs -> os/foo.rs\n",
                    "?? os/gpu/device/\n"):
            self.assertTrue(cold_reasons(dirty(dict(source_status=old))))
        self.assertEqual(dirty(dict(source_status="")), [])
        with self.assertRaises(ValueError):
            dirty({})

    def test_blocked_cold_writer_does_not_own_compiler(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from eval.live import serving, writer
        with tempfile.TemporaryDirectory() as root:
            build = Path(root) / "build"
            build.mkdir()
            program = """from pathlib import Path
from eval.live import writer
import sys
print('waiting', flush=True)
with writer(Path(sys.argv[1]), warm=False):
    print('running', flush=True)
"""
            with serving(build, Path(root)):
                cold = subprocess.Popen([sys.executable, "-c", program, str(build)],
                                        stdout=subprocess.PIPE, text=True)
                self.assertEqual(cold.stdout.readline().strip(), "waiting")
                with self.assertRaises(subprocess.TimeoutExpired):
                    cold.wait(timeout=.1)
                with writer(build, warm=True):
                    self.assertIsNone(cold.poll())
            with cold:
                self.assertEqual(cold.communicate(timeout=5)[0].strip(), "running")
                self.assertEqual(cold.returncode, 0)

    def test_preflight_reports_the_rollout_before_compiling(self):
        from eval.live import plan_build
        frozen = dict(source={"commit": "HEAD"}, inputs=[], linux=None)
        flags = dict(cargo_features=[], rustflags="", compiler="rustc", dirty_paths=[])
        cold = dict(repo="HEAD", pass_=True, reuse_state=frozen, runtime=flags)
        for name, expected in [("os/net/stack.rs", "warm-reuse"), ("os/memory/tier.rs", "warm-reload"),
                               ("os/gpu/device.rs", "restart-required")]:
            result = plan_build(cold, frozen, dict(flags, dirty_paths=[name]))
            self.assertEqual(result["application"], expected)
            if expected != "warm-reuse":
                self.assertIn(name, result["reason"])
