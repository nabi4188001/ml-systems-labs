# Lab 9: Benchmarking and Acceleration Concepts

## 1. Goal
The goal of this lab is to benchmark the Lab 7 Fashion-MNIST CNN on a laptop CPU **honestly**: write the protocol
first, then measure latency percentiles and cold start, throughput against batch size, thread scaling, a
roofline-style compute/memory classification, energy and carbon, and finally compare PyTorch with ONNX Runtime and
say whether the gap is larger than run-to-run noise.

## 2. Method
- **Protocol first (Task 1)**: [`protocol.md`](protocol.md) was written before any measurement and follows the
  Reddi Ch. 12.4 benchmark components (problem, workload, metrics, harness, run rules, system, interpretation).
  Its constants (seed 42, warm-up 10, repetitions 100, 10 blocks, 8 threads) live in `src/common.py`, so code and
  text cannot drift. Every script logs the power source, load average and versions into its results JSON.
- **Workload**: Lab 7 baseline `BigCNN` (fp32, 1.04 M params, 92.63% test acc, 0.118 GFLOP per image) and its
  Lab 8 ONNX export (opset 17). Input: one 1×1×28×28 N(0,1) tensor, seed 42, allocated once outside the timed region.
- **Harness**: `time.perf_counter()` around exactly one call under `torch.inference_mode()`. Warm-up calls are
  timed too but kept separate (used for the cold-start analysis).
- **System**: Apple M1 (4 performance + 4 efficiency cores), 8 GB LPDDR4X-4266, macOS, Python 3.11.5,
  PyTorch 2.3.1 (BLAS = Apple Accelerate), ONNX Runtime 1.18.0 CPU EP, CodeCarbon 2.4.2.
- **Scripts**: `src/task2_latency.py` … `src/task7_pt_vs_ort.py`; outputs in `results/`.

## 3. Results

### Task 2: Single-sample latency and cold start (`results/task2_latency.txt`)
| Series | n | p50 (ms) | p95 (ms) | p99 (ms) | mean | std | min | max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Protocol run (1 block) | 100 | 0.668 | 1.336 | 1.498 | 0.799 | 0.262 | 0.565 | 1.669 |
| **Pooled, 10 blocks** | 1000 | **0.630** | **1.346** | **1.508** | 0.756 | 0.260 | 0.533 | 1.733 |

Across the 10 blocks, p50 ranged from 0.612 to 0.668 ms and p99 from 1.418 to 1.570 ms.

![Latency histogram and cold start](results/latency_hist_coldstart.png)

- The distribution is **bimodal and right-skewed**. Most calls fall in a tight peak at 0.55–0.70 ms, and a flat
  second population sits at 0.8–1.6 ms. So p95 is 2.1× p50, and the mean (0.756) is higher than the median. The
  likely cause is calls that land partly on the efficiency cores or wait for a sleeping worker thread (macOS gives
  no control over core placement). Reporting only the mean or p50 would hide this tail.
- **Cold start** (5 fresh processes):

  | Stage | Time |
  | :--- | :--- |
  | `import torch` + project code | 1.0–1.1 s |
  | Model load | 5–15 ms |
  | First forward call | 1.3–16 ms, median 2.6 ms = **4.2× the warm p50** |

  Process 1 was the very first and paid 16 ms on call 1 (cold page cache and instruction cache). Fresh processes
  needed 1 to 39 calls before staying within 1.5× of their own steady state, and process 3 was still noisy around
  call 20. Even inside a warm process, warm-up call 1 of block 1 took 4.06 ms.
- **Conclusion**: the 10 warm-up calls in the protocol remove most of the cold-start effect, but not always all
  of it. For a real service, the user-visible cold start is dominated by the ~1 s import, not the first
  inference.

### Task 3: Throughput vs batch size (`results/task3_throughput.txt`)
Three rotated rounds, each point 10 warm-up + 100 calls, 8 threads. p50 is the median of the round p50s.

| Batch | p50 (ms) | p95 (ms) | ms / image | Images/s | Range over rounds | Gain vs previous |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.698 | 2.516 | 0.698 | 1432 | 650–1453 | – |
| 2 | 2.184 | 4.712 | 1.092 | 916 | 716–1336 | −36% |
| 4 | 3.691 | 7.314 | 0.923 | 1084 | 908–1115 | +18% |
| 8 | 6.511 | 7.843 | 0.814 | 1229 | 1220–1333 | +13% |
| 16 | 16.274 | 19.667 | 1.017 | 983 | 951–991 | −20% |
| 32 | 23.994 | 26.657 | 0.750 | 1334 | 1303–1335 | +36% |
| 64 | 35.953 | 46.256 | 0.562 | 1780 | 1753–1797 | +33% |
| **128** | 58.005 | 74.976 | **0.453** | **2207** | 2160–2213 | +24% |

![Throughput vs batch](results/throughput_vs_batch.png)

- **Throughput does not stop improving within the tested range.** It is still +24% from 64 to 128, and batch 128
  is the first batch that reaches 90% of the peak. The best result is 2207 img/s, only **1.5× batch 1**.
- **The protocol's mechanical rule fails on this curve.** That rule ("first doubling with < 10% gain") fires at
  batch 2. The curve is non-monotonic: from batch 1 to 16 it is flat or falling (about 900–1400 img/s), and it
  only climbs from batch 32 on. Batches 1–4 vary a lot between rounds (battery power, see §4). The **dip at batch
  16 repeats in all 3 rounds** (951–991 img/s), so it is not noise. It most likely marks a change of conv kernel
  path inside PyTorch; that was not investigated further.
- **Why the gain is small**: at batch 1 the CNN already runs at ~186 GFLOP/s (Task 5), because the four convs
  already form large matrix products (H·W = 784 or 196 rows). Batching mainly amortizes per-call overhead and
  improves reuse of the 4 MB of weights. It costs latency: batch 128 takes 58 ms per call versus 0.7 ms.

### Task 4: Thread scaling (`results/task4_threads.txt`)

**Measurement pitfall found.** In PyTorch 2.3.1 on macOS, the thread pool is sized by the thread count in force at
the *first* parallel op in the process. A later `torch.set_num_threads(k)` in the same process has almost no
effect:

| Thread-count sequence in one process | Batch-128 latency (ms) |
| :--- | :--- |
| 8, then 8 | 57.6, 56.4 |
| 1, then 8 | 166.6, **154.3** (still runs as 1 thread) |
| 8, then 2, then 8 | 56.4, **58.3** (the drop to 2 is ignored), 56.8 |

The first version of this task swept threads inside one process. It reported a "1.1× speedup at 8 threads",
which was really 1 thread every time. The final version runs **every (threads, batch, round) point in a fresh
process** and asserts `torch.get_num_threads()` in the child: 3 rotated rounds × 5 settings × 2 batches.

| Threads | Batch 1 p50 (ms) | Speedup | Efficiency | Batch 128 p50 (ms) | Speedup | Efficiency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.736 | 1.00 | 100% | 167.7 | 1.00 | 100% |
| 2 | 0.581 | 1.27 | 63% | 94.4 | 1.78 | 89% |
| 4 | **0.458** | **1.61** | 40% | 58.8 | 2.85 | 71% |
| 8 | 0.599 | 1.23 | 15% | 56.9 | 2.95 | 37% |
| max (= 8) | 0.603 | 1.22 | 15% | 56.7 | 2.96 | 37% |

The separate "8" and "max" runs (both 8 threads) agree within 1%, a built-in repeatability check.

![Thread scaling](results/thread_scaling.png)

- **Batch 128** scales well up to 4 threads (2.85×, 71% efficiency), then flattens: going from 4 to 8 threads
  gains only 3%. The extra 4 threads land on the **efficiency cores**, which are much slower. The slowest thread
  then sets the pace of each parallel region, so they add almost nothing.
- **Batch 1** has too little work per op to split. It peaks at 4 threads (1.61×) and gets **slower** at 8 (1.23×),
  where synchronization and E-core stragglers cost more than they give. The p95 at 8 threads (1.43 ms) is 2.3×
  that at 4 threads (0.62 ms), which explains the slow tail in Task 2.
- **Practical result**: for single-sample serving on this M1, **4 threads beat the default of 8** on both p50
  (0.46 vs 0.60 ms) and tail latency.

### Task 5: Roofline (`results/task5_roofline.txt`)

**Peaks.** Memory bandwidth: **68.25 GB/s**, from Apple's published memory type (LPDDR4X-4266 on a 128-bit bus:
4266 MT/s × 16 B). Apple publishes **no CPU FLOP/s figure for the M1**, so two compute roofs are used:

| Roof | Peak (fp32) | Ridge point | Source |
| :--- | :--- | :--- | :--- |
| NEON SIMD | 542 GFLOP/s | 7.9 FLOP/B | Derived: 4 P-cores × 3.2 GHz × 4 FMA pipes × 4 lanes × 2 = 410, plus 4 E-cores × 2.06 GHz × 2 × 4 × 2 = 132 |
| AMX matrix unit | ~1.5 TFLOP/s | 22.0 FLOP/B | Unofficial third-party measurement |

The AMX roof applies because PyTorch 2.3.1 on macOS uses Apple Accelerate for BLAS, which runs matmul on AMX.

| Matmul n | p50 (ms) | AI (FLOP/B) | Achieved GFLOP/s | % NEON peak | % AMX peak | Classification |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 128 | 0.005 | 21.3 | 875 | 162% | 58% | at the ridge; overhead-bound (5 µs call) |
| 256 | 0.029 | 42.7 | 1156 | 213% | 77% | **compute-bound** |
| 512 | 0.200 | 85.3 | 1339 | 247% | 89% | **compute-bound** |
| 1024 | 2.163 | 170.7 | 993 | 183% | 66% | **compute-bound** |
| 2048 | 19.059 | 341.3 | 901 | 166% | 60% | **compute-bound** |

| Element-wise add, N | Data touched | p50 (ms) | Achieved GB/s | % of 68.25 GB/s |
| :---: | :---: | :---: | :---: | :---: |
| 2¹⁰ | 12 KiB | 0.0007 | 18.4 | 27% (call overhead) |
| 2¹⁴ | 192 KiB | 0.0025 | 78.6 | 115% (L1/L2) |
| 2¹⁸ | 3 MiB | 0.0175 | 180.2 | 264% (in L2) |
| 2²⁰ | 12 MiB | 0.131 | 96.1 | 141% (L2 + SLC) |
| 2²² | 48 MiB | 1.070 | 47.0 | 69% |
| 2²⁴ | 192 MiB | 4.390 | 45.9 | 67% |
| 2²⁶ | 768 MiB | 17.55 | **45.9** | **67%** |

![Roofline](results/roofline.png)

- **Matmul (n ≥ 256) is compute-bound.** Its arithmetic intensity, n/6, is far above both ridge points. It reaches
  0.9–1.34 TFLOP/s, which is **up to 2.5× the NEON peak**. That is only possible because Accelerate dispatches to
  the AMX unit, so a roofline drawn from the SIMD peak alone would be wrong for this machine. Efficiency drops past
  n = 512: B (4 MB at n = 1024, 16 MB at n = 2048) no longer fits in the 12 MB performance-core L2, so tiles must
  be re-fetched. n = 128 sits right at the ridge, but a 5 µs call is really dominated by call overhead.
- **Element-wise add is memory-bound at every size.** At AI = 1/12 FLOP/B it sits ~260× left of the ridge. Its
  achieved FLOP/s (4–15 GFLOP/s) is < 3% of the compute peak and is set entirely by bandwidth. Once the data
  exceeds the caches (> 24 MiB), bandwidth plateaus at **46 GB/s = 67% of the published DRAM peak**, a typical
  sustained fraction. Smaller sizes "beat" the DRAM roof because they run from cache, which has a higher roof of
  its own. The smallest sizes are latency- and overhead-bound.
- **The Lab 7 CNN** has an estimated AI of 23 FLOP/B at batch 1 and 113 FLOP/B at batch 128 (bytes = weights +
  input + every conv/linear output written once and read once). Both are at or right of the ridge, so the CNN is
  *nominally* compute-bound. Yet it reaches only 186 and 265 GFLOP/s, 12–18% of the AMX roof. **The limit is
  neither roof**: it is the non-GEMM work (im2col, ReLU, max-pool, layout copies) and per-op dispatch overhead.
  That is consistent with the weak batch scaling in Task 3.

### Task 6: Energy and carbon (`results/task6_energy.txt`)
CodeCarbon 2.4.2 offline tracker, Poland grid (633 gCO₂eq/kWh), sampled every 1 s.

| Run | Device | Time (s) | CPU W | GPU W | RAM W | Energy (Wh) | gCO₂eq | Wh / 1k images |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Training: BigCNN, 8 epochs, 440k images | MPS | 184.1 | 5.0 | 0.0 | 3.0 | 0.409 | 0.259 | 0.0009 |
| Inference: 10k test images at batch 1 | CPU | 15.2 | 5.0 | 0.0 | 3.0 | 0.034 | 0.021 | 0.0034 |

- One training run used **12× the energy** of one pass over the test set, or about **121,000 single-image
  predictions**. Above that inference volume, the deployed model's lifetime energy is dominated by inference, not
  training (Reddi §18.3.4).
- Per image, inference at batch 1 is **3.8× more expensive** than a training step at batch 128. Batch-1 serving
  wastes most of the hardware (Tasks 3 and 5).
- **Why these are estimates, not measurements:**
  1. **No power sensor was read.** macOS `powermetrics` needs root, so CodeCarbon fell back to its *constant TDP
     model*. That means a fixed 5 W CPU (50% of a 10 W M1 TDP entry) and 3 W RAM (from 8 GB). Energy is therefore
     just time × constant: the 0.41 Wh is really "184 s × 8 W". It carries no information about how hard the chip
     worked.
  2. **Training ran on the GPU (MPS), which CodeCarbon does not see** on this platform (GPU = 0 W). The real
     training energy is higher.
  3. The carbon intensity is a yearly national average for Poland, not the grid mix at the time of the run.
     Embodied carbon of the laptop is ignored.
  4. The laptop was on battery: battery charge/discharge losses and power-saving behaviour are not modelled.

  Treat these numbers as order-of-magnitude bookkeeping. The *ratio* training/inference is more robust than either
  absolute value, because both use the same constant power.

### Task 7: PyTorch vs ONNX Runtime (`results/task7_pt_vs_ort.txt`)
Same protocol for both runtimes: same input, 8 intra-op threads each, 10 **interleaved** blocks (PT, ORT, ORT, PT,
…) of 10 warm-up + 100 calls. Run-to-run variation is the spread of the 10 block medians.

| Batch | Runtime | p50 | p95 | p99 | Block-median range | CV of block medians |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | PyTorch | **0.588** | 1.345 | 1.708 | 0.558–0.629 | 3.7% |
| 1 | ONNX Runtime | 0.834 | 1.122 | 2.005 | 0.796–0.864 | 2.1% |
| 128 | PyTorch | **57.5** | 93.2 | 147.7 | 56.7–61.3 | 2.3% |
| 128 | ONNX Runtime | 110.5 | 165.8 | 217.2 | 101.6–118.9 | 4.8% |

| Batch | ORT − PT (median) | 95% bootstrap CI | Mann-Whitney p | Largest run-to-run spread | Verdict |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | +0.247 ms (+42%) | [+0.224, +0.259] | 0.00018 | 0.071 ms | **Exceeds variation** |
| 128 | +52.2 ms (+91%) | [+46.5, +55.2] | 0.00018 | 17.3 ms | **Exceeds variation** |

![PyTorch vs ONNX Runtime](results/pt_vs_ort.png)

- **On this M1, PyTorch is faster than ONNX Runtime**: 1.42× at batch 1 and 1.91× at batch 128. The block medians
  of the two runtimes do not overlap at either batch size. Both differences are 3–4× larger than the worst
  run-to-run spread, and the CIs exclude 0.
- **One exception is the batch-1 tail.** ORT's p95 (1.12 ms) is *lower* than PyTorch's (1.35 ms), so ORT has the
  tighter distribution even though its median is slower.
- **Likely reason**: PyTorch's convs end in Accelerate's sgemm on the AMX unit (Task 5). ORT's CPU EP uses its own
  MLAS kernels, which use NEON only. ORT at batch 128 achieves 15.06 GFLOP / 0.1105 s = 136 GFLOP/s, a quarter of
  the NEON roof, against PyTorch's 265 GFLOP/s.
- **Contrast with Lab 8.** Lab 8 reported the *opposite* at batch 1 (ORT 0.54 ms vs PyTorch 1.37 ms), from a
  single series per runtime with PyTorch measured first. That Lab 8 PyTorch figure was also 1.9× Lab 7's own
  measurement of the same model (0.715 ms). So that run was disturbed, and its conclusion does not survive a
  controlled protocol. Lab 8's "1 thread" column also changed the thread count mid-process, which Task 4 shows is
  unreliable.

## 4. Deviations from the protocol (reported, not hidden)
1. **Power: all runs were on battery** (`power_source: "Battery Power"` in every JSON; load average 3.6 at the
   start). The protocol requires AC power, but the run went ahead on battery at the student's request. Expected
   effect: more variance at small batches (Task 3's batch 1–4 rounds vary up to 2×) and a possibly lower absolute
   speed. The comparisons are still valid, because both sides of every comparison were interleaved under the same
   conditions. The absolute numbers should be re-measured on AC before being quoted elsewhere.
2. **Tasks 3 and 4 use 3 rotated rounds** (each still 10 warm-up + 100 calls). A first single-pass run gave
   inconsistent numbers (e.g. batch 128 at 8 threads = 154 ms in Task 4 vs 58 ms in Task 3).
3. **Task 4 runs each point in a fresh process.** This came from the thread-pool finding above. The protocol
   assumed `torch.set_num_threads` works mid-process, and it does not.
4. **Task 3's "stops improving" rule was too fragile** for a non-monotonic curve. A second criterion (first batch
   reaching 90% of peak) is reported alongside it.

## 5. Conclusions
1. **Single numbers lie.** Batch-1 latency has p50 0.63 ms, but p95 is 2.1× higher. A first call in a fresh process
   is 4× p50, and a process start adds ~1 s. A one-shot measurement (Lab 8) even got the ranking of two runtimes
   backwards.
2. **More resources do not mean linearly more speed on a hybrid CPU.** Beyond the 4 performance cores, threads
   bring nothing at batch 128 and make batch 1 *slower*. Batch size raises throughput only 1.5× by batch 128.
3. **Matmul is compute-bound, and only reaches its roof because Accelerate uses the AMX unit. Element-wise add is
   memory-bound at 67% of DRAM peak. The CNN sits in between and is limited by non-GEMM overhead, not by either
   roof.**
4. **ONNX Runtime is not automatically faster.** Here it is 1.4–1.9× slower than PyTorch, a gap well outside
   run-to-run variation, because PyTorch has the better kernel backend for this chip.
5. **Without a power sensor, CodeCarbon numbers are estimates** (time × constant power). The ratio of one training
   run to ~121k inferences is the useful takeaway.
