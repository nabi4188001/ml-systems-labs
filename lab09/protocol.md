# Lab 9 Benchmark Protocol (written before any measurement)

This protocol was fixed **before** collecting any Lab 9 numbers. Every script in `src/` follows it, and
`src/common.py` holds the constants below so the code cannot quietly drift from the text. Any deviation is
reported in the report (Section 4), not silently fixed.

Structure follows the benchmark components of Reddi Ch. 12.4: problem definition, dataset, model, metrics,
harness, system specification, run rules, result interpretation.

## 1. Problem definition
How fast, how variable and how energy-hungry is **single-sample inference** of the Lab 7 Fashion-MNIST CNN on
this laptop's CPU, and does ONNX Runtime change it? Secondary questions: how throughput scales with batch
size and threads, and whether simple kernels (matmul, element-wise add) are compute- or memory-bound here.

## 2. Workload (system under test)
| Item | Value |
| :--- | :--- |
| Model | Lab 7 baseline `BigCNN`, fp32, 1.04 M params, 92.63% test acc (`lab07/checkpoints/baseline.pt`) |
| ONNX model | Lab 8 export of the same weights (`lab08/checkpoints/baseline.onnx`, opset 17, dynamic batch) |
| Input | 1 × 1 × 28 × 28 fp32 tensor (normalized Fashion-MNIST shape); random N(0,1) values, seed 42. Real images are not needed: the CNN has no data-dependent control flow, so its cost does not depend on pixel values |
| Mode | `model.eval()` + `torch.inference_mode()`, device CPU |
| Scope | Model forward call only (no data loading, pre/post-processing, Python import or model load), except the cold-start test, which deliberately includes load time |

## 3. Metrics
- **Latency**: wall-clock time of one forward call (`time.perf_counter`, ns resolution), reported as **p50, p95,
  p99**, plus mean, std, min, max. Never a single run, never mean only.
- **Throughput**: images/s = batch size / p50 latency of one batched call.
- **Speedup** (threads): p50(1 thread) / p50(k threads), compared against ideal linear speedup k.
- **Roofline**: achieved FLOP/s = 2n³ / t for n×n matmul; achieved bandwidth = 3·4·N / t bytes/s for an fp32 add of N elements (read a, read b, write c).
- **Energy / carbon**: kWh and kg CO₂-eq from CodeCarbon (estimates, see §8).

## 4. Harness and run rules
| Rule | Value |
| :--- | :--- |
| Seed | 42 (`torch.manual_seed`, `numpy.random.seed`) |
| Warm-up | **10** untimed calls before every timed series (the warm-up calls are still recorded separately to study cold start) |
| Repetitions | **100** timed calls per series |
| Timer | `time.perf_counter()` around exactly one call; no printing or allocation inside the timed region; input tensor allocated once before the loop |
| Threads | `torch.set_num_threads(8)` (= `os.cpu_count()`) unless the experiment varies threads; ONNX Runtime `intra_op_num_threads` set to the same value; inter-op = 1 for ORT (sequential executor) |
| Run-to-run variation | Each comparison series is repeated in **10 independent blocks** (each with its own warm-up). The spread of the 10 block medians is the run-to-run variation. For PyTorch vs ORT the blocks alternate (PT, ORT, PT, ORT, …) so slow drift (heat, background work) hits both equally |
| Cold start | Measured in **5 fresh Python processes**: process start → import → model load → first call, and calls 1–10 with no warm-up |
| Order | Scripts run one at a time, never in parallel |
| Statistic for comparisons | Difference of median latencies with a 95% bootstrap CI (10,000 resamples of the block medians) and a Mann-Whitney U test on block medians. A difference is called real only if it is larger than the run-to-run spread **and** the CI excludes 0 |

## 5. Controlled conditions (checked and logged by every script)
1. Laptop **plugged in** (the script reads `pmset -g batt` and stores the power source in every results JSON; a run on battery is flagged).
2. All other apps closed (browser, IDE indexing, Slack, Spotify, cloud sync); Low Power Mode off.
3. No other heavy process: the scripts log the 1-min load average before starting.
4. Laptop on a hard surface, lid open, not touched during the run; 60 s idle before the first script.
5. Same Python env for all runs (`.venv`, versions logged).

## 6. System specification (logged automatically to `results/env.json`)
Apple M1 (4 performance cores @ 3.2 GHz + 4 efficiency cores @ 2.06 GHz), 8 GB unified LPDDR4X-4266,
macOS, Python 3.11, PyTorch 2.3.1 (BLAS = Apple Accelerate), ONNX Runtime 1.18.0 (CPU EP), CodeCarbon 2.4.2.

## 7. Experiments
| Task | Sweep | Per point |
| :--- | :--- | :--- |
| 2 Latency percentiles + cold start | batch 1 | 10 warm-up + 100 timed, ×10 blocks; cold start in 5 fresh processes |
| 3 Throughput vs batch | batch ∈ {1, 2, 4, 8, 16, 32, 64, 128} | 10 warm-up + 100 timed |
| 4 Thread scaling | threads ∈ {1, 2, 4, 8, max=8} at batch 1 and batch 128 | 10 warm-up + 100 timed |
| 5 Roofline | matmul n ∈ {128, 256, 512, 1024, 2048}; add N = 2¹⁰ … 2²⁶ | 10 warm-up + 100 timed (fewer reps only if one call > 1 s) |
| 6 Energy | one training run (Lab 7 baseline recipe: 8 epochs, Adam 1e-3, batch 128, MPS) and one inference run (10,000 test images at batch 1, CPU) | CodeCarbon offline tracker, country POL, sample every 1 s |
| 7 PyTorch vs ONNX Runtime | batch 1 and batch 128 | 10 warm-up + 100 timed, ×10 interleaved blocks |

## 8. Interpretation rules and known limitations
- Percentiles, not means, describe tail latency; p99 of 100 samples rests on ~1 sample, so p99 is read together with the max and the 10-block spread.
- "Stops improving" for throughput = the first batch size after which doubling the batch gives < 10% more images/s.
- macOS gives no control over P-/E-core placement or frequency; this is a known source of variance and is reported, not hidden.
- CodeCarbon numbers are **estimates**: without `sudo powermetrics` it cannot read the M1's power sensors and falls back to a TDP/constant model; the carbon intensity is a national average (Poland), not the real-time grid mix.
- Results hold for this laptop, this software stack and this model only.
