# Lab 10: Deployment and MLOps

## 1. Goal
The goal of this lab is to turn the Lab 7 Fashion-MNIST CNN into a small but real **inference service**. The model is
loaded once behind a validated FastAPI API. Unit, API and regression tests run in GitHub Actions on every push. The
service is load-tested with Locust and compared with the Lab 9 offline numbers. Every request is logged, input drift
is detected and alerted, and a retraining policy decides when the model must be rebuilt. The lab ends with the hidden
technical debt that this system still carries (Reddi Ch. 13).

## 2. Method
- **Artifact (Task 1, `src/task1_artifact.py`)**: the Lab 7 baseline `BigCNN` (fp32, 1,044,490 params) is copied to
  `model/baseline.pt` and frozen by its SHA-256 in `model/model_meta.json`. This is the same model Lab 9 benchmarked,
  so online and offline latency can be compared directly. The script also freezes the 1000-image regression set
  (`data/regression_1000.npz`, raw uint8, seed 42) and the drift reference (`data/drift_reference.npz`: mean pixel
  intensity of 5000 *training-split* images). Only this script needs the full dataset. The service and CI use only
  the frozen files (5 MB in total, committed).
- **Service (Task 2, `app/`)**: `preprocessing.py` (contract + validation), `model.py` (architecture, loading),
  `monitoring.py` (logging, drift, policy), `main.py` (FastAPI). Served by uvicorn with 1 worker.
- **Tests (Task 3, `tests/`)**: pytest, 38 tests. CI workflow in `.github/workflows/lab10-ci.yml` (Task 5).
- **Load test (Task 4, `src/task4_loadtest.py`, `loadtest/locustfile.py`)**: the script starts the real service in a
  subprocess and runs Locust headless at 1, 10, 50 and 100 users. Each user is closed-loop with no think time, so
  users = requests in flight. Each level gets 5 s of warm-up (discarded) and 40 s of measurement. Raw client
  latencies are collected for exact percentiles (Locust's own percentiles are rounded into buckets). Server-side
  handler and model-only times are taken from `requests.jsonl` for the same time window.
- **Drift (Task 6, `src/task6_drift_demo.py`)**: a sensitivity sweep over simulated shifts, then a live demo over
  HTTP with 4 simulated days of traffic.
- **System**: Apple M1 (4P + 4E cores), 8 GB, macOS, Python 3.11.5, PyTorch 2.3.1, FastAPI 0.111.0, uvicorn 0.30.1,
  Locust 2.28.0, SciPy 1.13.1. **Power: battery** (as in Lab 9; see §4).

## 3. Results

### Task 1: Model artifact and schemas (`results/task1_artifact.txt`)
| Item | Value |
| :--- | :--- |
| Artifact | `model/baseline.pt`, sha256 `53d0871b…af88b2`, checked at start-up (the service refuses to start on mismatch) |
| **Input schema** | `{"image": 28×28 numbers}`: one grayscale image, float32, normalized `(pixel/255 − 0.2860) / 0.3530`, so every value must lie in **[−0.8102, 2.0227]** |
| **Output schema** | `probabilities` (10 softmax floats, sum 1), `prediction` (argmax), `label`, `confidence`, `model_version`, `latency_ms` |
| Lab 8 test accuracy | 0.9263 |
| Re-check through the service preprocessing, 10k images | **0.9263** (identical, so no training/serving skew) |
| Fixed 1000-image regression set | accuracy 0.9240 |
| **Regression threshold** | 0.9263 − 0.02 = **0.9063** (margin +1.77 points) |

The service accepts only *normalized* input. A client that forgets to normalize sends values up to 255, and the range
check rejects them with a message that states the formula. Without that check, the request would silently return a
wrong class.

### Task 2: REST service (`app/main.py`)
| Endpoint | Behaviour |
| :--- | :--- |
| `GET /health` | `200 {"status":"ok","model_loaded":true,"model_version":"fashion-bigcnn-baseline@53d0871bf00e","uptime_s":…}`, or 503 if no model is loaded |
| `POST /predict` | validates the input, runs the model, logs the request, returns the output schema |
| `GET /drift` | current sliding-window drift report (extra, for monitoring) |

- **Load once**: the model is loaded in the FastAPI `lifespan` hook (≈10 ms), not per request. Start-up from process
  start to the first healthy `/health` took 1.7 s, almost all of it `import torch` (Lab 9: ~1 s).
- **Clear 400 errors**: FastAPI's default answer to a bad body is a 422 with a raw pydantic dump. A custom handler
  maps both pydantic errors and the service's own `InputError` to `400 {"error":"invalid_input","detail":…}`.
  Examples:

  | Bad input | `detail` |
  | :--- | :--- |
  | 27 rows | `'image' must have 28 rows, got 27` |
  | short row | `row 27 must have 28 values, got 10` |
  | raw pixels 0–255 | `values must be normalized to [-0.8102, 2.0227] (x = (pixel/255 - 0.286) / 0.353); got min=255.0000, max=255.0000` |
  | NaN / inf | `'image' contains NaN or infinite values` |
  | wrong key / strings / broken JSON | `request body must be JSON {"image": 28x28 numbers}; problem at '…': …` |

- **Threads**: `TORCH_THREADS` defaults to **1**. This was changed after the load test (see Task 4).

### Task 3: Tests (`tests/`, 38 tests, 2–3 s locally)
| File | What it checks |
| :--- | :--- |
| `test_preprocessing.py` (18) | normalization formula and dtype, uint8 vs [0,1] input give the same result, range endpoints, round-trip, 9 malformed inputs rejected with the right message, tolerance for float rounding, tensor shapes, input hash, drift feature |
| `test_api.py` (12) | `/health`; valid `/predict` (10 probs, sum 1, argmax = prediction, correct class); deterministic output (dropout off); 6 bad bodies → 400 with clear text; malformed JSON → 400; **each prediction writes exactly one log line** and a rejected request writes none |
| `test_regression.py` (4) | **accuracy on the fixed 1000 images ≥ 0.9063**; threshold equals `model_meta.json`; artifact hash equals meta; the HTTP path and the offline path give identical predictions on 20 images |
| `test_monitoring.py` (4) | PSI ≈ 0 on identical data and > 0.2 on a shift; KS/PSI alert rule; monitor writes one alert and suppresses repeats (cooldown); retraining policy truth table |

The architecture is copied into `app/model.py` rather than imported from Lab 7, so the service does not depend on the
training code. The checkpoint is loaded with `strict=True`, so if either copy changes, CI fails rather than the
service.

### Task 4: Load test (`results/task4_loadtest*.txt`, `results/loadtest*.png`)
**Run A: `TORCH_THREADS=4`** (the Lab 9 best setting for a single caller):

| Users | Requests | Fail | Req/s | p50 (ms) | p95 (ms) | p99 (ms) | Server model-only p50 / p99 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 18,888 | 0 | 476 | 1.83 | 3.46 | 5.37 | 0.72 / 2.39 |
| 10 | 22,077 | 0 | 556 | 16.17 | 25.43 | 53.98 | 7.92 / 30.96 |
| 50 | 19,272 | 0 | 485 | 99.58 | 132.07 | 196.31 | **79.06** / 141.81 |
| 100 | 21,876 | 0 | 550 | 175.15 | 232.06 | 272.86 | 13.74 / 104.31 |

**Run B: `TORCH_THREADS=1`** (now the default):

| Users | Requests | Fail | Req/s | p50 (ms) | p95 (ms) | p99 (ms) | Server model-only p50 / p99 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 19,395 | 0 | 488 | 1.94 | 2.28 | 4.21 | 0.92 / 1.18 |
| 10 | 34,812 | 0 | **877** | 11.05 | 14.84 | 18.43 | 4.98 / 8.74 |
| 50 | 34,559 | 0 | 870 | 56.93 | 64.39 | 86.34 | 5.39 / 16.27 |
| 100 | 33,081 | 0 | 833 | **120.30** | **140.33** | **161.72** | 5.51 / 11.87 |

**Lab 9 offline** (same model, batch 1, 8 threads, 1000 calls): p50 **0.630**, p95 1.346, p99 1.508 ms. Lab 9 at
4 threads: p50 0.458 ms.

![Load test, 1 thread](results/loadtest_threads1.png)

- **At 1 user, the online p50 is about 3× the offline p50** (1.83–1.94 ms vs 0.63 ms). The server's model-only time
  (0.72–0.92 ms) is close to Lab 9. The extra ~1 ms is HTTP, JSON parsing of 784 floats, pydantic validation,
  logging, and the Locust client running on the same laptop. So for a model this small, **the model is less than
  half of what the user waits for**, even with no load.
- **The service saturates at about 10 users.** Throughput is flat from 10 to 100 users (870–877 req/s in run B), so
  extra users only wait in the queue. Little's law confirms it: 100 users / 833 req/s = 120 ms, which is exactly the
  measured p50. At 100 users the server spends ~5.5 ms in the model, and the other ~115 ms is waiting for a free
  thread or for the event loop.
- **4 torch threads is the wrong setting for a server.** Lab 9 measured one caller, where 4 threads were best.
  Here, FastAPI runs a sync endpoint in a thread pool (up to 40 threads), so many inferences run at once. With
  4 intra-op threads each, the 8 cores are heavily oversubscribed: model-only p50 jumped to **79 ms** at 50 users,
  about 100× the idle value. With 1 thread, run B gave **1.5–1.6× the throughput** and **31% lower p50 and 41% lower p99
  at 100 users**. A single user loses only 0.1 ms. The rule: parallelize **across requests**, not inside one request.
  Run A at 100 users looks better on model time (13.7 ms) than at 50 users. At that point the bottleneck has moved
  to the single event loop parsing JSON, so fewer inferences overlap. The end-to-end latency still got worse.
- **No failures** in ~204k measured requests across both runs, so the service degrades through queueing, not errors. It has
  no timeouts or load shedding, though, so under overload the queue (and latency) would grow without limit.

**Side finding: alert storm.** During these *clean* load tests, the drift monitor wrote **202 alerts** (4.4% of
~4,600 checks; `results/task4_false_alarms.txt`). Locust replays only 200 distinct images with replacement, so each
200-request window holds duplicates and is not an i.i.d. sample, which the KS test assumes. Checking every 50
requests at 500–900 req/s also gives ~10 tests per second, so a p < 0.01 false positive is bound to happen often.
The fix was an **alert cooldown** (`ALERT_COOLDOWN_S = 300`: one alert per incident, repeats are counted in
`suppressed_since_last`). The retraining decision is also left to the daily batch job, not to single window alerts.

### Task 5: Continuous integration (`.github/workflows/lab10-ci.yml`)
On every push (any branch), on pull requests, and on manual dispatch: checkout → Python 3.11 (pip cache) → CPU-only
`torch==2.3.1` from the PyTorch wheel index → `lab10/requirements.txt` → `pytest` → upload the JUnit report as an
artifact. CI needs no dataset download, because the model and the regression set are committed.

| Run | Commit | Result | Link |
| :--- | :--- | :--- | :--- |
| Passing | `main` @ 72a8b1e | ✅ 38 passed | [run 48282387273](https://github.com/nabi4188001/ml-systems-labs/actions/runs/48282387273) |
| Deliberately failing | `ci-fail-demo`, threshold raised above the model's accuracy (see below) | ❌ test step failed: `accuracy 0.9240 < threshold 0.9700` | [run 48282416376](https://github.com/nabi4188001/ml-systems-labs/actions/runs/48282416376) |

The failing run is produced on a separate branch `ci-fail-demo`, by setting `LAB8_ACC = 0.99` in
`tests/test_regression.py` (so the threshold is 0.97 > 0.924). The test then fails with
`accuracy 0.9240 < threshold 0.9700`. `test_threshold_matches_meta` fails as well, because the threshold no longer matches `model_meta.json`. Both are exactly the message a real regression would produce. The branch is
not merged.

### Task 6: Monitoring, drift and retraining (`results/task6_drift.txt`, `results/drift_demo_*`)
**Request log.** Every successful `/predict` appends one line to `logs/requests.jsonl`:
```json
{"time":"2026-12-09T10:17:40.686+00:00","input_hash":"a095aca18265a967","prediction":4,"confidence":0.99999,"latency_ms":0.945,"model_ms":0.911,"mean_intensity":0.56904}
```
`input_hash` is the first 16 hex characters of the SHA-256 of the validated float32 input. It identifies repeated
inputs without storing the image. `mean_intensity` is the drift feature.

**Detector.** On each check, the last 200 requests' mean pixel intensity is compared with 5000 training images using
`scipy.stats.ks_2samp` and PSI (10 bins at the reference deciles). **Alert if KS p < 0.01 or PSI > 0.2.** The check
runs every 50 requests, the alert goes to `logs/alerts.jsonl` and to the server log as `WARNING`, and there is a 300 s
cooldown.

**Part A: what the detector can and cannot see** (50 random windows of 200 per shift, accuracy on the fixed 1000):

| Simulated shift | Mean intensity | Accuracy | Drop (pts) | KS p (median) | PSI (median) | Alert rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| none | 0.290 | 0.924 | 0.0 | 0.52 | 0.053 | **0%** |
| brightness +0.02 | 0.309 | 0.930 | −0.6 | 0.031 | 0.081 | 32% |
| brightness +0.05 | 0.339 | 0.926 | −0.2 | 1.6e-6 | 0.253 | 100% |
| brightness +0.10 | 0.387 | 0.880 | 4.4 | 2.5e-18 | 1.165 | 100% |
| brightness +0.20 | 0.477 | 0.798 | 12.6 | 2.3e-56 | 3.669 | 100% |
| contrast ×0.8 | 0.232 | 0.926 | −0.2 | 1.5e-6 | 0.366 | 100% |
| contrast ×0.6 | 0.174 | 0.916 | 0.8 | 6.0e-29 | 2.087 | 100% |
| Gaussian noise sd 0.10 | 0.309 | 0.847 | **7.7** | 9.2e-3 | 0.097 | 54% |
| horizontal flip | 0.290 | **0.719** | **20.5** | 0.65 | 0.047 | **0%** |

- With i.i.d. windows of clean data, the false-alarm rate is 0/50. The storm in Task 4 came from non-i.i.d. traffic.
- The detector is **very sensitive to global intensity changes**: +0.05 brightness is always caught. But the model
  tolerates those changes (−0.2 points), so these alerts are "the inputs changed", not "the model got worse".
- It is **blind to changes that keep the mean**. Noise costs 7.7 points but is caught only half the time. A
  horizontal flip costs **20.5 points and is never detected**, because the mean intensity is exactly unchanged.
  Input drift on one summary feature is only a proxy for accuracy. That is why the retraining policy also has an
  accuracy rule.

**Part B: live demonstration over HTTP.** The real service was started, and 1000 requests were sent in 4 simulated
"days" of 250: day 1 clean, days 2–4 with brightness +0.05. The images are still valid input, so validation lets
them through. **Validation does not catch drift.**

Server log (`results/drift_demo_server.log`):
```
2026-12-09 11:17:39,176 INFO lab10.api: loaded fashion-bigcnn-baseline@53d0871bf00e in 10 ms, torch threads=1, logs -> lab10/logs/drift_demo
2026-12-09 11:17:40,156 WARNING lab10.monitoring: DRIFT ALERT: KS p=3.13e-05 (thr 0.01), PSI=0.146 (thr 0.2), mean intensity 0.328 vs ref 0.287
```
Alert record (`results/drift_demo_alerts.jsonl`):
```json
{"level":"ALERT","type":"input_drift","suppressed_since_last":0,"time":"2026-12-09T10:17:40.153+00:00","feature":"mean_intensity","window":200,"n_current":200,"ks_stat":0.1684,"ks_p":3.13e-05,"psi":0.1458,"current_mean":0.3277,"reference_mean":0.2868,"alert":true}
```
The alert fired at request #349, about 100 shifted requests into day 2. That is when the shifted part of the
200-window became large enough. KS fired first (p = 3e-5) while PSI was still 0.146, so using both tests gave a
faster alert than PSI alone.

**Daily batch job + retraining policy** (`monitoring.daily_drift` and `retraining_decision` over the request log):

| Day | Traffic | Mean int. | KS p | PSI | Drift alert | Streak | Accuracy* | Retrain |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | clean | 0.298 | 0.14 | 0.029 | no | 0 | 0.900 | no |
| 2 | brightness +0.05 | 0.339 | 1.2e-7 | 0.201 | **yes** | 1 | 0.924 | no |
| 3 | brightness +0.05 | 0.333 | 4.9e-7 | 0.232 | **yes** | 2 | 0.912 | no |
| 4 | brightness +0.05 | 0.337 | 4.0e-7 | 0.217 | **yes** | 3 | 0.956 | **YES**: drift alert on 3 consecutive days |

\* Accuracy uses the known labels of the demo images, standing in for labels that arrive later in production. With
250 images per day it has a ±1.7-point standard error, so the clean day 1 (0.900) is not significantly worse.

**Retraining trigger policy**
1. **Drift rule**: retrain when the *daily* drift test (all requests of the day vs the training reference) alerts on
   **3 consecutive days**. One alert day only opens an investigation: one odd day (a holiday, a promotion, a new
   product photo studio) should not trigger an expensive retrain, but a lasting shift should.
2. **Accuracy rule**: retrain when accuracy on freshly labelled production samples is **more than 5 points below the
   reference** (0.924 on the regression set; 0.9263 on the full test set). This rule does not wait 3 days, because
   it measures the actual harm. It also covers the blind spots of the drift rule (noise, flips).
3. **After retraining**, the new model must pass the same CI regression test (≥ 0.9063 on the fixed 1000), plus
   reach at least the old model's accuracy on recent labelled data, before it replaces the artifact. Its SHA-256 goes
   into `model_meta.json`, and the old artifact stays available for rollback. The drift reference is rebuilt from
   the new training data.
4. Window alerts (cooldown 300 s) page a human. They never retrain anything on their own.

In the demo, the drift rule fired on day 4, as intended. The accuracy rule did not fire, which is correct, because
+0.05 brightness does not hurt this model (Part A).

### Hidden technical debt (Reddi Ch. 13; Sculley et al., "Hidden Technical Debt in ML Systems")
**1. Training/serving skew through duplicated preprocessing and model code, with the client owning normalization.**
The normalization constants (0.2860 / 0.3530) and the `BigCNN` definition now exist in two places (`lab07/src/common.py`
and `lab10/app/`), and the contract makes *every client* implement the normalization too. If the training pipeline
changes its normalization (for example, recomputing the mean on new data during a retrain), nothing in the service
breaks: requests stay in the valid range and predictions just become slightly wrong. The current guards are partial.
`task1_artifact.py` asserts the constants match at export time. `strict=True` catches architecture changes. The
range check catches only clients that forget to normalize entirely, not ones that normalize slightly differently.
*Payback*: ship the preprocessing **with** the artifact (store mean/std in `model_meta.json`, or export a TorchScript
or ONNX graph that takes raw uint8 pixels and normalizes inside), and accept raw pixels at the API, so there is one
source of truth.

**2. Monitoring and configuration debt: magic thresholds and a single proxy feature.** The monitoring rests on
untested configuration: KS p < 0.01, PSI > 0.2, window 200, check every 50, cooldown 300 s, 3 days, 5 points. These
numbers came from the lab manual, not from this system's traffic. This lab already showed what that costs: the same
thresholds produced **202 false alerts** in 15 minutes of clean but non-i.i.d. traffic (Task 4). They also **missed a
20.5-point accuracy loss** from flipped images (Part A), because the detector watches a single summary statistic.
The accuracy rule depends on a labelling pipeline that **does not exist yet**. Until it does, the only working
trigger is the proxy one. This is the "monitoring a proxy" and "configuration debt" pattern: the system looks
monitored but the real-world signal (accuracy) is unobserved.
*Payback*: add more drift features (per-class prediction distribution and confidence histograms, which react to
flips and noise, plus an embedding-level test), calibrate thresholds on replayed real traffic, and build a small
labelling loop (for example, 100 random requests per day sent for human labels).

Smaller debts noted: the request log grows without rotation or retention policy; the Locust client and the server
share one laptop, so the load numbers include client contention; the service has no request timeout or load shedding.

## 4. Deviations and limitations (reported, not hidden)
1. **Battery power** (`power_source: "Battery Power"` in the JSONs), the same as Lab 9. Load average was very high
   during the 100-user levels because Locust, uvicorn and torch all ran on the same 8 cores. Absolute req/s are
   therefore a lower bound for a dedicated server. The 1- vs 4-thread comparison used identical conditions.
2. **Each concurrency level is one 40 s run**, not repeated blocks as in Lab 9. With 19k–35k requests per level, the
   percentiles are stable within a run, but run-to-run variation was not measured.
3. **"Days" in the drift demo are simulated** as consecutive 250-request batches, because a real 4-day run was not
   possible in the lab. The policy code works on daily groups of the log, so it runs unchanged on real dates.
4. The thread default was changed to 1 **after** the load test, based on that test. The drift demo already ran with
   1 thread. The alert cooldown was added after the load test and is in place for the drift demo.
5. Docker is optional: a `Dockerfile` is provided but was not built or run in this lab.

## 5. Conclusions
1. **The deployed prototype works**: one artifact frozen by hash, loaded once, a strict input contract with clear 400
   errors, 38 tests including an accuracy regression gate (0.924 ≥ 0.9063) running in CI on every push.
2. **Online latency is not offline latency.** At 1 user, the request costs 3× the Lab 9 model time. Beyond ~10
   users, latency is almost all queueing (Little's law: 100 / 833 req/s = 120 ms = measured p50).
3. **The best offline setting was the wrong online setting.** Lab 9's 4 threads oversubscribe the CPU under concurrent
   requests. 1 thread gave 1.5–1.6× throughput and 31–41% lower p50/p99 at 100 users.
4. **Drift detection is easy to build and easy to get wrong.** The KS + PSI detector catches a +0.05 brightness shift
   at request #349 and triggers retraining after 3 drifting days, as the policy says. But it raised 202 false alarms
   on non-i.i.d. traffic and missed a 20.5-point accuracy drop from flipped images. Input drift is a proxy, so a
   labelled accuracy signal is still needed.

## How to run
```bash
cd lab10
python src/task1_artifact.py                         # freeze artifact + data (needs ../data and lab07)
python -m pytest                                     # tests (same as CI)
uvicorn app.main:app --port 8000                     # serve; try GET /health, POST /predict, GET /drift
python src/task4_loadtest.py                         # load test (TORCH_THREADS=1 RUN_TAG=_threads1 for run B)
python src/task6_drift_demo.py                       # drift sweep + live drift/retraining demo
```
