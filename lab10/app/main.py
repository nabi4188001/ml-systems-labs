import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import preprocessing as pp
from .model import CLASSES, LAB_DIR, MODEL_PATH, file_sha256, load_meta, load_model, predict_proba
from .monitoring import Monitor

# ==========================================
# Task 2: FastAPI inference service
# ==========================================
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
log = logging.getLogger('lab10.api')

LOG_DIR = os.environ.get('LOG_DIR', os.path.join(LAB_DIR, 'logs'))
REFERENCE_PATH = os.path.join(LAB_DIR, 'data', 'drift_reference.npz')
# Lab 9 Task 4: 4 intra-op threads gave the best batch-1 latency for ONE caller. Under concurrent load
# (Lab 10 Task 4) the request thread pool already runs many inferences in parallel, and 4 threads each
# oversubscribe the 8 cores: 1 thread gave 1.5-1.6x the throughput and 31% lower p50 at 100 users. Default = 1.
TORCH_THREADS = int(os.environ.get('TORCH_THREADS', '1'))


class PredictRequest(BaseModel):
    image: List[List[float]] = Field(..., description='28x28 grayscale image, float32, normalized as '
                                                     '(pixel/255 - 0.2860) / 0.3530')


class PredictResponse(BaseModel):
    probabilities: List[float]
    prediction: int
    label: str
    confidence: float
    model_version: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The model is loaded ONCE here, not per request.
    torch.set_num_threads(TORCH_THREADS)
    t0 = time.perf_counter()
    app.state.model = load_model()
    meta = load_meta()
    sha = file_sha256(MODEL_PATH)
    if sha != meta['sha256']:
        raise RuntimeError(f'model artifact hash {sha[:12]} does not match model_meta.json {meta["sha256"][:12]}')
    app.state.meta = meta
    app.state.version = f"{meta['name']}@{sha[:12]}"
    app.state.monitor = Monitor(LOG_DIR, np.load(REFERENCE_PATH)['mean_intensity'])
    app.state.started = time.time()
    log.info('loaded %s in %.0f ms, torch threads=%d, logs -> %s',
             app.state.version, 1000 * (time.perf_counter() - t0), torch.get_num_threads(), LOG_DIR)
    yield
    app.state.model = None


app = FastAPI(title='Fashion-MNIST classifier (Lab 10)', version='1.0', lifespan=lifespan)


def bad_request(msg):
    return JSONResponse(status_code=400, content={'error': 'invalid_input', 'detail': msg})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # FastAPI would answer 422 with a long pydantic dump; the contract says: clear 400 errors.
    errs = exc.errors()
    first = errs[0] if errs else {}
    where = '.'.join(str(p) for p in first.get('loc', []) if p != 'body')
    return bad_request(f"request body must be JSON {{\"image\": 28x28 numbers}}; "
                       f"problem at '{where or 'body'}': {first.get('msg', 'invalid')}")


@app.exception_handler(pp.InputError)
async def input_error_handler(request: Request, exc: pp.InputError):
    return bad_request(str(exc))


@app.get('/health')
def health():
    ok = getattr(app.state, 'model', None) is not None
    body = {'status': 'ok' if ok else 'unavailable', 'model_loaded': ok,
            'model_version': getattr(app.state, 'version', None),
            'uptime_s': round(time.time() - app.state.started, 1) if ok else 0.0}
    return JSONResponse(status_code=200 if ok else 503, content=body)


@app.post('/predict', response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    a = pp.validate(req.image)                  # raises InputError -> 400
    t1 = time.perf_counter()
    probs = predict_proba(app.state.model, pp.to_tensor(a))[0]
    model_ms = 1000 * (time.perf_counter() - t1)
    pred = int(probs.argmax())
    conf = float(probs[pred])
    latency_ms = 1000 * (time.perf_counter() - t0)
    app.state.monitor.log_request(pp.input_hash(a), pred, conf, latency_ms, model_ms, pp.mean_intensity(a))
    return PredictResponse(probabilities=[round(float(p), 6) for p in probs], prediction=pred,
                           label=CLASSES[pred], confidence=conf, model_version=app.state.version,
                           latency_ms=round(latency_ms, 3))


@app.get('/drift')
def drift():
    """Current drift report over the sliding window (also runs automatically every 50 requests)."""
    return app.state.monitor.check()
