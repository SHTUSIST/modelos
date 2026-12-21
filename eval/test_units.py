# SPDX-License-Identifier: MIT
import unittest

from eval.units import _intent, _patch, _state, _transition, units


class UnitTests(unittest.TestCase):
    def test_automatic_shares_return_to_policy_control(self):
        for tier in ("ram", "vram"):
            share, auto = tier + "_share", tier + "_auto"
            schema = {share: dict(value=8, min=0, max=2**64 - 1),
                      auto: dict(value=1, min=0, max=1)}
            before, after = _patch(schema, {share: 0})
            self.assertEqual((before, after), ({auto: 1}, {auto: 0, share: 0}))
            schema[share]["value"] = 16
            self.assertEqual(_state(schema, after), before)
            self.assertEqual(_patch(schema, {auto: 0})[1], {auto: 0, share: 16})
            schema[auto]["value"] = 0
            self.assertEqual(_patch(schema, {auto: 1}), ({auto: 0, share: 16}, {auto: 1}))
            with self.assertRaises(ValueError):
                _patch(schema, {auto: 1, share: 8})

    def test_joint_patch_and_scopes(self):
        schema = {"policy.eviction": dict(min=1, max=2, value=2),
                  "disk.read_lanes": dict(min=1, max=4, value=1)}
        patch = {"disk.read_lanes": 4, "policy.eviction": 1}
        self.assertEqual(_patch(schema, patch), ({"disk.read_lanes": 1, "policy.eviction": 2}, patch))
        for invalid in (0, 3, True, 1.0, "1"):
            with self.assertRaises(ValueError):
                _patch(schema, {**patch, "policy.eviction": invalid})
        adapters = units("http://localhost:8000", 7)
        for adapter in adapters.values():
            self.assertTrue(set(adapter.requires) <= adapters.keys())
        with self.assertRaises(ValueError):
            adapters["disk"].prepare("patch", patch)
        with self.assertRaises(ValueError):
            adapters["policy"].prepare("flush", {})
        with self.assertRaises(ValueError):
            adapters["tuning"].undo("patch", {"target": "foreign"})

    def test_undo_never_consumes_another_generation(self):
        prior = dict(active=3, latest=5, queued=0, previous=0)
        self.assertEqual(_transition(prior, prior), "unstarted")
        self.assertEqual(_transition(prior, dict(prior, latest=6, queued=6)), "pending")
        installed = dict(prior, latest=6, active=6, previous=3)
        self.assertEqual(_transition(prior, installed), "installed")
        for stale in (dict(installed, previous=1), dict(installed, latest=7), dict(prior, latest=2)):
            with self.assertRaises(RuntimeError):
                _transition(prior, stale)

    def test_boot_owner_is_a_real_rollback_target(self):
        initial = dict(active=0, latest=0, queued=0, previous=None, failed=0, rolled_back=0)
        attempt = dict(initial, latest=1)
        self.assertEqual(_transition(initial, dict(attempt, previous=0, active=1)), "installed")
        for reason in ("failed", "rolled_back"):
            self.assertEqual(_transition(initial, dict(attempt, **{reason: 1})), "original")
        with self.assertRaises(RuntimeError):
            _transition(initial, dict(attempt, active=1))

    def test_control_origin_must_not_change_the_request_target(self):
        for invalid in ("file:///tmp", "http://a:b@guest", "http://guest?x=1", "http://guest#x"):
            with self.assertRaises(ValueError):
                units(invalid, 1)

    def test_lost_request_needs_barrier_then_guarded_inverse(self):
        change = dict(revision=5, before={"net.ingress": 8}, after={"net.ingress": 4})
        def snapshot(revision, current):
            return dict(revision=revision, parameters={"net.ingress": dict(value=current)})
        initial = snapshot(5, 8)
        self.assertEqual(_intent(change, initial, False), b"_revision=5&net.ingress=4")
        self.assertEqual(_intent(change, initial, True), b"_revision=5")
        self.assertIsNone(_intent(change, snapshot(6, 8), True))
        for revision in (6, 10):  # nested changes may have been undone first
            self.assertEqual(_intent(change, snapshot(revision, 4), True),
                             f"_revision={revision}&net.ingress=8".encode())
        for invalid in (snapshot(4, 8), snapshot(6, 12), snapshot(None, 8), snapshot(5, 4)):
            with self.assertRaises(RuntimeError):
                _intent(change, invalid, True)
        with self.assertRaises(RuntimeError):
            _intent(change, snapshot(6, 8), False)

    def test_read_only_guest_does_not_advertise_mutations(self):
        disk = units("http://localhost", 7)["disk"]
        old = dict(parameters={"disk.read_lanes": {"value": 3}})
        self.assertEqual(disk.description(old)["actions"], ())
        self.assertEqual(disk.description(dict(old, revision=0))["actions"], ("patch",))
        self.assertEqual(disk.description(dict(parameters={}, revision=0))["actions"], ())

    def test_inverse_seeds_the_old_grant_without_pinning_it(self):
        for tier in ('ram', 'vram'):
            auto, share = tier + '_auto', tier + '_share'
            record = dict(before={auto:1}, after={auto:0, share:256}, revision=4, grants={share:128})
            current = dict(revision=5, parameters={share:dict(value=256), auto:dict(value=0)})
            self.assertEqual(_intent(record, current, True), f'_revision=5&{auto}=1&{share}=128'.encode())

    def test_running_guest_supplies_new_adapter_and_dependencies(self):
        manifest = {'tuning': [[], ['']], 'cache': [['tuning'], ['cache.']]}
        adapters = units('http://localhost', 1, manifest)
        self.assertEqual(set(adapters), set(manifest))
        self.assertEqual(adapters['cache'].requires, ('tuning',))
        self.assertTrue(adapters['cache']._accepts('cache.pages'))
        self.assertFalse(adapters['cache']._accepts('disk.read_lanes'))
        for bad in ([['absent'], ['cache.']], [[], ['']], [['cache'], ['cache.']]):
            with self.assertRaises(ValueError):
                units('http://localhost', 1, dict(manifest, cache=bad))
