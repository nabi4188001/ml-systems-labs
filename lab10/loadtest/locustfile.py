"""
Task 4: Locust user for the /predict endpoint.
Closed loop: each simulated user sends the next request as soon as the previous answer arrives (no think time),
so "concurrency" = number of users = requests in flight.
Raw client-side latencies after a warm-up period are written to $RAW_OUT so exact percentiles can be computed
(Locust's own percentiles are rounded into buckets).
"""
import json
import os
import random
import time

import numpy as np
from locust import HttpUser, constant, events, task

LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WARMUP_S = float(os.environ.get('WARMUP_S', '5'))
RAW_OUT = os.environ.get('RAW_OUT')

_d = np.load(os.path.join(LAB_DIR, 'data', 'regression_1000.npz'))
_imgs = ((_d['images'][:200].astype(np.float32) / 255.0 - 0.2860) / 0.3530)
# pre-serialized bodies: the client should spend its CPU on sending, not on json.dumps
PAYLOADS = [json.dumps({'image': img.round(5).tolist()}).encode() for img in _imgs]

_t_start = None
_samples = []          # (latency_ms, ok)


@events.test_start.add_listener
def _on_start(environment, **kw):
    global _t_start
    _t_start = time.time()


@events.request.add_listener
def _on_request(request_type, name, response_time, response_length, exception, **kw):
    if _t_start is not None and time.time() - _t_start >= WARMUP_S:
        _samples.append((response_time, exception is None))


@events.quitting.add_listener
def _on_quit(environment, **kw):
    if RAW_OUT:
        with open(RAW_OUT, 'w') as f:
            json.dump({'latency_ms': [s[0] for s in _samples], 'ok': [s[1] for s in _samples],
                       'measured_s': time.time() - _t_start - WARMUP_S}, f)


class PredictUser(HttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        self.client.post('/predict', data=random.choice(PAYLOADS),
                         headers={'Content-Type': 'application/json'}, name='/predict')
