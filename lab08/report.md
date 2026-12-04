# Lab 8: Quantization and Export

## 1. Goal
The goal of this lab is to take the Fashion-MNIST models from Lab 7 (baseline, structured-pruned, distilled student) and reduce their numerical precision from fp32 to int8, then export them for deployment. First, one weight tensor is quantized by hand at 8, 4 and 2 bits to see where the error comes from. Then dynamic and static post-training quantization (PTQ) are applied to the whole model, the fp32 model is exported to ONNX and checked numerically, and all seven variants are compared on accuracy, size and real CPU latency to choose a model for Cloud, Edge, Mobile and TinyML. The lab also commits the individual project baseline (Task 6).

## 2. Method
- **Models and data** (`src/common.py`): The data loader, models, evaluation and latency code are reused from Lab 7 (`lab07/src/common.py`), and the Lab 7 checkpoints are loaded: baseline `BigCNN` (1.04 M params, 92.63%), "pruned" = structured 50% filters (463k params, 92.91%), "distilled" = `SmallCNN` student, seed 0 (98.8k params, 91.75%). Accuracy is on the 10,000-image test set.
- **Hardware and backend**: Apple M1 (ARM), PyTorch 2.3.1, so the quantization backend is **qnnpack** (fbgemm is the x86 backend and is not available on Apple Silicon: `supported_engines = ['qnnpack', 'none']`). Latency is the CPU median of 500 calls at batch 1 (8 threads), 300 calls at batch 1 with 1 thread, and 40 calls at batch 256, after warm-up, as in Lab 7. Size is the `torch.save` file of the state dict.
- **Task 1: manual quantization** (`src/task1_manual_quant.py`): Symmetric quantization with zero-point 0: `scale = max|W| / qmax`, `q = clamp(round(W / scale), -qmax, qmax)`, `W_hat = q * scale`, with qmax = 127 (8-bit), 7 (4-bit) and 1 (2-bit). Per-tensor uses one scale for the whole tensor; per-channel uses one scale per output channel. The main tensor is `fc1.weight` (128 × 6272, 77% of all parameters); `conv4.weight` (128 × 128 × 3 × 3) is done too as a conv example. Error is the MSE between `W` and `W_hat`, also given as SQNR = 10·log10(mean(W²)/MSE).
- **Task 2: dynamic PTQ** (`src/task2_dynamic_quant.py`): `quantize_dynamic(model, {nn.Linear}, qint8)`. Weights are stored as int8 and activations are quantized on the fly for each batch. PyTorch only supports Linear/LSTM/GRU for dynamic quantization, so the convs stay fp32.
- **Task 3: static PTQ** (`src/task3_static_quant.py`): FX graph mode (`prepare_fx` → calibrate → `convert_fx`) with the default qnnpack qconfig (per-tensor activations, per-channel weights). FX mode is used because the Lab 7 models call `F.relu` functionally, which eager-mode fusion cannot see; FX fuses conv+ReLU and linear+ReLU automatically. Calibration: **500 random training images** (seed 0). To show why the calibration set matters, the same procedure was repeated with 500 Gaussian-noise images, 500 images of one class (trouser), 500 all-background (blank) images, and 4 other random 500-image subsets.
- **Task 4: ONNX** (`src/task4_onnx.py`): `torch.onnx.export` of the fp32 baseline (opset 17, dynamic batch axis), checked with `onnx.checker`, run in ONNX Runtime 1.18.0 (CPU execution provider). The outputs are compared with PyTorch on all 10,000 test images (100,000 logits) with atol = 1e-4. The `.onnx` file is written to `lab08/checkpoints/` and is not committed.
- **Task 5: combined table** (`src/task5_variants.py`): Seven variants. "+ quant" means static int8 (Task 3 procedure, same 500 calibration images), because it quantizes the convs as well. All seven are measured back to back in one process, so this is the table to compare latencies with (single runs of Tasks 2–4 moved by ±0.4 ms at batch 1 and ±15 ms at batch 256).
- **Task 6: project milestone** (`project/`): see Results.

## 3. Results

**Task 1: Manual quantization error** (`results/task1_manual_quant.txt`, `results/manual_quant_mse.png`):

Round trip of the first five `fc1` weights at 8 bits per-tensor (scale = 0.3526 / 127 = 0.002777):
| | | | | | |
| :--- | :---: | :---: | :---: | :---: | :---: |
| W | −0.00612 | 0.00049 | 0.00080 | 0.01037 | 0.00994 |
| q (int8) | −2 | 0 | 0 | 4 | 4 |
| W_hat | −0.00555 | 0.0 | 0.0 | 0.01111 | 0.01111 |

| Tensor | Bits | Scheme | MSE | SQNR (dB) | Weights mapped to 0 | Levels used |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| fc1 | 8 | per-tensor | 6.44e-07 | 33.2 | 6.4% | 207 / 255 |
| fc1 | 8 | per-channel | **2.13e-07** | 38.0 | 2.1% | 255 / 255 |
| fc1 | 4 | per-tensor | 1.52e-04 | 9.5 | 70.3% | 14 / 15 |
| fc1 | 4 | per-channel | **6.65e-05** | 13.1 | 31.8% | 15 / 15 |
| fc1 | 2 | per-tensor | 1.32e-03 | 0.1 | 99.8% | 3 / 3 |
| fc1 | 2 | per-channel | 1.18e-03 | 0.6 | 88.2% | 3 / 3 |
| conv4 | 8 | per-tensor | 6.09e-07 | 37.0 | 2.5% | 206 / 255 |
| conv4 | 8 | per-channel | **2.58e-07** | 40.7 | 1.3% | 249 / 255 |
| conv4 | 4 | per-tensor | 2.04e-04 | 11.7 | 43.2% | 14 / 15 |
| conv4 | 4 | per-channel | **8.52e-05** | 15.5 | 24.3% | 15 / 15 |
| conv4 | 2 | per-tensor | 2.86e-03 | 0.3 | 99.2% | 3 / 3 |
| conv4 | 2 | per-channel | 2.41e-03 | 1.0 | 93.6% | 3 / 3 |

The per-output-channel max|W| of fc1 ranges from 0.0177 to 0.3526 (median 0.2327), a 20x spread; for conv4 it is 0.0475 to 0.3430.

![Manual quantization MSE](results/manual_quant_mse.png)

**Task 2: Dynamic PTQ, backend qnnpack** (`results/task2_dynamic_quant.txt`; latencies from the Task 5 run):
| Model | Test acc | Size | b1 (ms) | b1, 1 thread (ms) | b256 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline fp32 | 92.63% | 3.99 MiB | 0.87 | 0.86 | 104.0 |
| Dynamic int8 (Linear only) | 92.61% | 1.69 MiB (2.4x smaller) | 2.45 | 2.45 | 118.1 |

**Task 3: Static PTQ, 500 random training images** (`results/task3_static_quant.txt`; latencies from the Task 5 run):
| Model | Test acc | Size | b1 (ms) | b1, 1 thread (ms) | b256 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline fp32 | 92.63% | 3.99 MiB | 0.87 | 0.86 | 104.0 |
| Static int8 (conv + linear) | 92.56% | 1.01 MiB (4.0x smaller) | 5.00 | 5.87 | 96.4 |

| Calibration set (500 images, same procedure) | Test acc after static int8 |
| :--- | :---: |
| **Random training images (seed 0)** | **92.56%** |
| 4 other random training subsets (seeds 1–4) | 92.49%, 92.57%, 92.51%, 92.53% |
| Gaussian noise N(0, 1) | 92.57% |
| One class only (trouser) | 92.54% |
| All-background (blank) images | **66.91%** |

**Task 4: ONNX export and validation** (`results/task4_onnx.txt`):
| Check | Result |
| :--- | :--- |
| `onnx.checker` | passed (opset 17, 3.99 MiB) |
| Max \|PyTorch − ONNX Runtime\| over 100,000 logits | **3.05e-05** |
| Outputs above 1e-4 | **0 → PASS** |
| Same predicted class / ONNX test acc | 100.00% / 92.63% |

| Runtime (fp32 baseline) | b1 (ms) | b1, 1 thread (ms) | b256 (ms) |
| :--- | :---: | :---: | :---: |
| PyTorch | 1.37 | 0.99 | 129.4 |
| ONNX Runtime (CPU EP) | **0.54** | 1.58 | 151.7 |

**Task 5: All variants** (`results/task5_variants.txt`, `results/variants_tradeoff.png`):
| Model | Test acc | Size | Size reduction | b1 (ms) | b1, 1 thread (ms) | b256 (ms) | Speed-up b256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline fp32 | 92.63% | 3.99 MiB | 1.0x | 0.87 | 0.86 | 104.0 | 1.00x |
| Pruned (structured 50%) | 92.91% | 1.77 MiB | 2.3x | 0.59 | 0.48 | 55.7 | 1.87x |
| Distilled student | 91.75% | 0.38 MiB | 10.5x | **0.44** | **0.32** | 36.8 | 2.82x |
| Dynamic quant (baseline) | 92.61% | 1.69 MiB | 2.4x | 2.45 | 2.45 | 118.1 | 0.88x |
| Static quant (baseline) | 92.56% | 1.01 MiB | 4.0x | 5.00 | 5.87 | 96.4 | 1.08x |
| Pruned + static quant | **92.96%** | 0.45 MiB | 8.9x | 4.74 | 4.77 | 39.3 | 2.65x |
| Distilled + static quant | 91.71% | **0.10 MiB (104 KiB)** | **39.4x** | 3.86 | 3.83 | **27.8** | **3.74x** |

![Variant trade-off](results/variants_tradeoff.png)

**Task 6: Individual project milestone** (`project/`): The project is the UCI Adult income task (>50K) from Lab 4. `project/src/data_pipeline.py` is the Lab 4 pipeline (OpenML ingestion into `data/`, stratified 70/30 split *before* cleaning, train-only duplicate removal (24 rows), derived features `capital_net` and `hours_per_age`, median/mode imputation, 1st/99th-percentile clipping, scaling and one-hot encoding fit on the training set only). `project/src/train_baseline.py` trains a LogisticRegression on it and saves the full pipeline to `project/models/baseline.joblib` (9.5 KiB) and the metrics with SHA-256 data hashes to `project/metrics.json`:

| n_train | n_test | Accuracy | F1 | Precision | Recall | ROC-AUC | Majority-class acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 34,165 | 14,653 | 85.78% | 0.670 | 0.754 | 0.602 | 0.910 | 76.07% |

Reproduce with `python project/src/train_baseline.py`.

## 4. Conclusions
1. **Every bit removed costs about 6 dB, and 2 bits is not usable with this scheme.** Going from 8 to 4 bits on fc1 lowered SQNR from 33.2 to 9.5 dB (−23.7 dB for 4 bits, close to the theoretical 6.02 dB per bit), and MSE rose 237x. At 2 bits, symmetric quantization has only the levels {−s, 0, +s} with s = max|W|, so any weight with |w| < max|W|/2 is rounded to 0. That was 99.8% of fc1: W_hat is almost all zeros and the SQNR is 0.1 dB, i.e. the error is as large as the weights themselves. The rule stops working below 4 bits because the error is no longer small rounding noise. The weights are bell-shaped and concentrated near 0, while the scale is set by a few outliers. Even at 4 bits, 70% of fc1 weights became 0.
2. **Per-channel scaling is always better, and it matters most when channel ranges differ.** Per-channel MSE was 3.0x lower than per-tensor at 8 bits and 2.3x lower at 4 bits for fc1 (2.4x for conv4). The reason is fc1's 20x spread of channel ranges: with one per-tensor scale, a channel whose weights are all below 0.0177 uses only ±6 of the 127 int8 levels (and is entirely zero at 4 bits). Per-channel gives every channel its full range of levels at the cost of storing 128 scales instead of 1, which is negligible. This is why PyTorch's static quantization uses per-channel weights by default. At 2 bits per-channel does not help much (0.6 dB), because 3 levels are too few in any channel.
3. **Dynamic quantization reduced size but did not speed anything up.** Accuracy was unchanged (−0.02 points) and the file shrank 2.4x, because fc1 (77% of parameters) became int8. But latency got worse (b256 118 vs 104 ms, b1 2.45 vs 0.87 ms). The Lab 7 profile already explains it: the convs do 98.6% of the MACs and dynamic quantization leaves them in fp32. The linear layers it does quantize gain little, because each call must first find the activation range and quantize the input on the fly. Dynamic quantization is designed for models dominated by Linear/LSTM layers (e.g. transformers, RNNs), not CNNs.
4. **Static quantization gives the biggest size reduction, but on this CPU backend it only pays off at large batch.** All layers became int8: 4.0x smaller, −0.07 points accuracy, and b256 is 1.08x faster. At batch 1, however, every int8 model took 3.8–5.9 ms, 6–12x *slower* than fp32. This is not compute: the distilled student does 8x fewer MACs than the baseline and still took 3.9 ms. It is a fixed cost per call (quantizing the input and dequantizing the output, plus qnnpack per-operator overhead in PyTorch 2.3.1 on macOS) that dominates when there is only one image of work. At batch 256 the cost is spread over 256 images and the int8 kernels win. So whether int8 is faster depends on the runtime and the batch size, not just on the bit width. On x86 with fbgemm or on mobile runtimes with optimised int8 kernels the result would likely be different, and should be measured there rather than assumed.
5. **Calibration must represent real data, because it sets the activation ranges that are then fixed forever.** In static quantization each layer's activation scale and zero-point are frozen from the ranges the observers saw during calibration. If the calibration activations are narrower than the real ones, real activations above the range are clipped (saturated) to the largest int8 value. If they are wider, the 256 levels are spread over values that never occur and resolution is wasted. Blank images are the clearest failure: they produce tiny activations, so real images were clipped everywhere and accuracy fell to 66.91% (−25.7 points) with no error message. 500 random training images gave 92.56%, and 4 other random subsets gave 92.49–92.57%, so *which* 500 images does not matter as long as they are drawn from the real distribution. Gaussian noise and a single class happened to work here (92.57%, 92.54%), because their activation ranges happen to be about as wide as real images' for this small model. That is luck, not a guarantee: a single class or synthetic data can easily miss the large activations of other classes, especially in deeper models.
6. **ONNX export preserved the model exactly within tolerance.** The maximum difference over 100,000 logits was 3.05e-5, below the 1e-4 limit, and all 10,000 predictions were identical (92.63%). The small differences come from different kernels summing in a different order in fp32. ONNX Runtime was the fastest option at batch 1 with 8 threads (0.54 vs 1.37 ms in the same run), but slower with 1 thread (1.58 vs 0.99 ms) and at batch 256 (152 vs 129 ms). Exporting to ONNX does not make the model faster by itself; its value is a portable, framework-independent file that mobile, edge and server runtimes can load.
7. **Quantization and pruning/distillation add up, because they reduce different things.** Pruning and distillation remove MACs (fewer channels), while quantization reduces bytes per weight. Together: pruned + static quant is 8.9x smaller, 2.65x faster at b256 and the *most* accurate model (92.96%); distilled + static quant is 39.4x smaller (104 KiB), 3.74x faster at b256 and loses 0.92 points. Quantization's accuracy cost was 0.04–0.07 points on every model, much smaller than the cost of distillation. In the plot, the two combined models dominate the b256 and size panels; at batch 1, the fp32 pruned and distilled models are best.
8. **Deployment choice (CPU measurements above):**
   - **Cloud: Pruned + static quant.** A server can batch requests, and at b256 this model is the most accurate (92.96%) and 2.65x faster than the baseline. If requests are served one at a time with strict latency targets, use the fp32 pruned model instead (0.59 ms, 92.91%), exported to ONNX for the serving runtime.
   - **Edge (e.g. Raspberry Pi / Jetson-class CPU, one camera frame at a time): Pruned (structured 50%), fp32.** It has the best accuracy (92.91%) with low batch-1 latency (0.48 ms single-thread) and only 1.77 MiB, which is no problem for an edge device. int8 would only be worth it if the edge runtime's int8 kernels are measured to be faster at batch 1, which was not the case here.
   - **Mobile: Distilled student (0.38 MiB, 0.32 ms single-thread, 91.75%), shipped through ONNX.** It is the fastest model at batch 1 and small enough for an app download and battery budget. If the phone has an NPU, use the Distilled + static quant version (104 KiB), because NPUs run int8 natively.
   - **TinyML (microcontroller, typically ≤ 1 MB flash, ~256 KB RAM, often no FPU): Distilled + static quant.** It is the only variant that fits in a few hundred KB (104 KiB of weights), and MCU kernels (e.g. CMSIS-NN) are int8-only anyway. The 0.92-point accuracy loss is the price of fitting on the device at all.
