# SPDX-License-Identifier: MIT
"""Observe the actual HTTP wire format, including a dropped scrape connection."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest

from eval.measure import observe, better, propose


def metrics(n, *, output=40, rejected=0):
    return f"""# TYPE modelos_requests_admitted_total counter
modelos_requests_admitted_total {4*n}
modelos_requests_rejected_total {rejected}
modelos_prompt_tokens_total {512*n}
modelos_completion_tokens_total {output*n}
modelos_ttft_seconds_count {4*n}
modelos_ttft_seconds_sum {n}.000000000
modelos_cpu_cycles_total NaN
modelos_instances{{state="ready"}} 1
"""


class Measure(unittest.TestCase):
    def setUp(self):
        self.frames = []
        self.close = False

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_GET(handler):
                body = self.frames.pop(0) if handler.path == '/metrics' else json.dumps(
                    dict(models=[dict(id='model', instance=7, image=9, state='ready')]))
                handler.send_response(200)
                handler.send_header('Content-Length', str(len(body)))
                if self.close:
                    handler.send_header('Connection', 'close')
                handler.end_headers()
                handler.wfile.write(body.encode())

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = 'http://%s:%s' % server.server_address

    def sample(self, start, end):
        self.frames = [start, end]
        return observe(self.url, .005)

    def test_window_and_decision(self):
        base = self.sample(metrics(1), metrics(2))
        self.assertEqual((base['admitted'], base['completion_tokens'], base['mean_ttft_s']), (4, 40, .25))
        gain = dict(base, start=base['end'], end=self.sample(metrics(2), metrics(3))['end'],
                    tokens_per_second=base['tokens_per_second'] * 1.1)
        self.assertTrue(better(base, gain, .05))
        self.assertFalse(better(base, gain, .2))
        self.assertFalse(better(base, base, 0))
        for change in [dict(models=[]), dict(rejected=1), dict(mean_ttft_s=.26),
                       dict(prompt_tokens=90), dict(start=base['start']), dict(first_tokens=0),
                       dict(tokens_per_second=float('inf')), dict(seconds=20*base['seconds']),
                       dict(first_tokens=3), dict(start={**base['end'], 'rejected': 1})]:
            self.assertFalse(better(base, {**gain, **change}, .05), change)

    def test_refuse_missing_reset_idle_or_reconnected(self):
        for end in [metrics(0), metrics(1), metrics(2).replace('8\n', 'NaN\n'),
                    metrics(2).replace('modelos_prompt_tokens_total', 'absent')]:
            with self.assertRaises(ValueError):
                self.sample(metrics(1), end)
        self.close = True
        with self.assertRaises(ValueError):
            self.sample(metrics(1), metrics(2))

    def test_refuse_declining_completions_and_bad_traffic(self):
        with self.assertRaises(ValueError):
            self.sample(metrics(1), metrics(2, rejected=1))
        with self.assertRaises(ValueError):
            self.sample(metrics(1), metrics(2).replace('modelos_ttft_seconds_sum 2.', 'modelos_ttft_seconds_sum 1.'))

    def test_joint_candidates_follow_the_workload(self):
        params = {k: dict(min=1, max=8, value=4) for k in
                  ['net.ingress', 'net.egress', 'disk.read_lanes', 'owner.pacing_divisor']}
        window = self.sample(metrics(1), metrics(2))
        patch = propose(params, window, 0)
        self.assertTrue({'net.ingress', 'disk.read_lanes', 'owner.pacing_divisor'} <= patch.keys())
        self.assertNotEqual(patch, propose(params, dict(window, prompt_tokens=1), 0))
        self.assertNotEqual(patch, propose(params, window, 1))
        for k in params:
            params[k]['value'] = 8
        self.assertTrue(all(1 <= n < 8 for n in propose(params, window, 0).values()))
        with self.assertRaises(ValueError):
            propose({}, window, 0)
