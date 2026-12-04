import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

# ==========================================
# Task 5: roofline-style experiment on the M1 CPU
#   matmul n x n (fp32):  FLOP = 2 n^3,  bytes (min) = 3 * 4 * n^2  -> arithmetic intensity n/6 FLOP/B
#   add c = a + b (fp32): FLOP = N,      bytes = 3 * 4 * N          -> intensity 1/12 FLOP/B
# ==========================================
MATMUL_N = [128, 256, 512, 1024, 2048]
ADD_N = [2 ** k for k in range(10, 27, 2)]          # 1 Ki .. 64 Mi elements (12 KiB .. 768 MiB touched)

# ---- Published / derived peaks for the Apple M1 (see report §2 for sources) ----
# Memory: LPDDR4X-4266 on a 128-bit bus -> 4266e6 transfers/s * 16 B = 68.3 GB/s (Apple-published memory type)
PEAK_BW = 68.25e9
# Compute: Apple publishes no CPU FLOP/s figure. Derived NEON fp32 peak (4 x 128-bit FMA pipes per P-core):
#   P: 4 cores * 3.2 GHz * 4 pipes * 4 lanes * 2 = 409.6 GFLOP/s;  E: 4 * 2.064 GHz * 2 pipes * 4 * 2 = 132 GFLOP/s
PEAK_NEON = 409.6e9 + 132.1e9
# PyTorch 2.3.1 on macOS uses Apple Accelerate BLAS, which runs matmul on the undocumented AMX matrix unit.
# Third-party microbenchmarks put the M1 P-cluster AMX at ~1.5 TFLOP/s fp32 (unofficial).
PEAK_AMX = 1.5e12

def time_kernel(fn, n_flop_like):
    """10 warm-up + 100 timed calls (protocol); fewer timed calls only if one call takes > 1 s."""
    w, _ = c.time_calls(fn, warmup=c.WARMUP, repeats=0)
    reps = c.REPEATS if np.median(w[-3:]) < 1000 else 10
    _, t = c.time_calls(fn, warmup=0, repeats=reps)
    return c.stats(t)

def cnn_traffic(model, batch):
    """FLOPs and a rough lower bound on DRAM bytes for one forward pass: weights once + input + every
    conv/linear output written once and read once (fp32). Ignores cache reuse/spills, so it is an estimate."""
    outs = []
    hooks = [m.register_forward_hook(lambda m, i, o: outs.append(o.numel()))
             for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(torch.zeros(batch, 1, 28, 28))
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    flops = 2 * c.lab7.count_macs(model) * batch
    bytes_ = 4 * (params + batch * 28 * 28 + 2 * sum(outs))
    return flops, bytes_

if __name__ == "__main__":
    env = c.env_snapshot()
    c.seed_all()
    res = {'env': env, 'peaks': {'bw_Bps': PEAK_BW, 'neon_flops': PEAK_NEON, 'amx_flops': PEAK_AMX,
                                 'ridge_neon': PEAK_NEON / PEAK_BW, 'ridge_amx': PEAK_AMX / PEAK_BW},
           'matmul': [], 'add': [], 'cnn': []}

    for n in MATMUL_N:
        a, b, out = torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)
        s = time_kernel(lambda: torch.mm(a, b, out=out), 2 * n ** 3)
        flops, bytes_ = 2 * n ** 3, 3 * 4 * n * n
        gf = flops / (s['p50'] / 1000)
        res['matmul'].append({**s, 'size': n, 'flops': flops, 'bytes': bytes_, 'ai': flops / bytes_,
                              'achieved_flops': gf, 'achieved_flops_best': flops / (s['min'] / 1000),
                              'pct_neon': gf / PEAK_NEON, 'pct_amx': gf / PEAK_AMX})
        print(f"matmul {n}: p50 {s['p50']:.3f} ms -> {gf / 1e9:.1f} GFLOP/s")

    for N in ADD_N:
        a, b, out = torch.randn(N), torch.randn(N), torch.empty(N)
        s = time_kernel(lambda: torch.add(a, b, out=out), N)
        bytes_ = 3 * 4 * N
        bw = bytes_ / (s['p50'] / 1000)
        res['add'].append({'N': N, 'mib_touched': bytes_ / 2 ** 20, **s, 'flops': N, 'bytes': bytes_, 'ai': 1 / 12,
                           'achieved_bw': bw, 'achieved_bw_best': bytes_ / (s['min'] / 1000),
                           'achieved_flops': N / (s['p50'] / 1000), 'pct_bw': bw / PEAK_BW})
        print(f"add N=2^{int(np.log2(N))}: p50 {s['p50']:.4f} ms -> {bw / 1e9:.1f} GB/s")
        del a, b, out

    model = c.load_baseline()
    for bsz in [1, 128]:
        flops, bytes_ = cnn_traffic(model, bsz)
        _, t = c.time_calls(c.pt_fn(model, bsz))
        s = c.stats(t)
        res['cnn'].append({'batch': bsz, **s, 'flops': flops, 'bytes_est': bytes_, 'ai': flops / bytes_,
                           'achieved_flops': flops / (s['p50'] / 1000)})

    # ---- Classification ----
    # Roofline bound for a kernel = min(peak_compute, AI * peak_bw). Compute-bound if AI > ridge point.
    # Achieved BW in the DRAM regime (> 24 MiB touched, beyond the 12 MiB P-L2 + 8 MiB SLC) is reported separately.
    dram_bw = [r['achieved_bw'] for r in res['add'] if r['mib_touched'] > 24]
    res['add_dram_bw_median'] = float(np.median(dram_bw)) if dram_bw else None
    for r in res['matmul'] + res['add'] + res['cnn']:
        r['bound_amx'] = 'compute' if r['ai'] > PEAK_AMX / PEAK_BW else 'memory'
        r['bound_neon'] = 'compute' if r['ai'] > PEAK_NEON / PEAK_BW else 'memory'
    c.save_json(res, 'task5_roofline.json')

    # ---- Roofline plot ----
    fig, ax = plt.subplots(figsize=(9, 6))
    ai = np.logspace(-2, 3, 300)
    ax.loglog(ai, np.minimum(PEAK_AMX, ai * PEAK_BW) / 1e9, 'k-', lw=2, label='roof: AMX (~1.5 TF, unofficial) / 68 GB/s')
    ax.loglog(ai, np.minimum(PEAK_NEON, ai * PEAK_BW) / 1e9, 'k--', lw=1.2, label='roof: NEON 8 cores (542 GF derived)')
    for r in res['matmul']:
        ax.loglog(r['ai'], r['achieved_flops'] / 1e9, 'o', color='#4C72B0', ms=8)
        ax.annotate(f"mm {r['size']}", (r['ai'], r['achieved_flops'] / 1e9), textcoords='offset points', xytext=(6, -10), fontsize=8)
    for r in res['add']:
        col = '#C44E52' if r['mib_touched'] > 24 else '#F4A6A6'
        ax.loglog(r['ai'] * (1 + 0.06 * np.log2(r['N'] / ADD_N[0]) / 2), r['achieved_flops'] / 1e9, 's', color=col, ms=6)
    ax.plot([], [], 's', color='#F4A6A6', label='add, fits in cache (<= 24 MiB)')
    ax.plot([], [], 's', color='#C44E52', label='add, DRAM (> 24 MiB)')
    ax.plot([], [], 'o', color='#4C72B0', label='matmul n x n')
    for r in res['cnn']:
        ax.loglog(r['ai'], r['achieved_flops'] / 1e9, '^', color='#55A868', ms=9)
        ax.annotate(f"CNN b{r['batch']}", (r['ai'], r['achieved_flops'] / 1e9), textcoords='offset points', xytext=(6, 4), fontsize=8)
    ax.plot([], [], '^', color='#55A868', label='Lab 7 CNN forward (bytes estimated)')
    ax.axvline(PEAK_AMX / PEAK_BW, color='grey', lw=.7, ls=':'); ax.axvline(PEAK_NEON / PEAK_BW, color='grey', lw=.7, ls=':')
    ax.set_xlabel('arithmetic intensity (FLOP / byte)'); ax.set_ylabel('achieved GFLOP/s (from p50)')
    ax.set_title('Roofline: Apple M1 CPU, PyTorch 2.3.1 (Accelerate BLAS), fp32, 8 threads')
    ax.legend(fontsize=8, loc='lower right'); ax.grid(True, which='both', alpha=.25)
    plt.tight_layout(); plt.savefig(os.path.join(c.RESULTS_DIR, 'roofline.png'), dpi=130)

    lines = [f"=== Task 5: roofline, {env['cpu']}, power: {env['power_source']} ===",
             f"Peaks: memory {PEAK_BW / 1e9:.1f} GB/s (LPDDR4X-4266 x 128 bit); NEON fp32 {PEAK_NEON / 1e9:.0f} GFLOP/s (derived); "
             f"AMX fp32 ~{PEAK_AMX / 1e12:.1f} TFLOP/s (unofficial)",
             f"Ridge points: NEON {PEAK_NEON / PEAK_BW:.1f} FLOP/B, AMX {PEAK_AMX / PEAK_BW:.1f} FLOP/B", "",
             "Matmul (C = A @ B):",
             f"{'n':>5} {'p50 ms':>9} {'p95 ms':>9} {'AI F/B':>7} {'GFLOP/s':>8} {'best':>7} {'%NEON':>6} {'%AMX':>5} {'bound (roof)':>13}"]
    for r in res['matmul']:
        lines.append(f"{r['size']:>5} {r['p50']:>9.3f} {r['p95']:>9.3f} {r['ai']:>7.1f} {r['achieved_flops'] / 1e9:>8.1f} "
                     f"{r['achieved_flops_best'] / 1e9:>7.1f} {r['pct_neon']:>6.0%} {r['pct_amx']:>5.0%} {r['bound_amx']:>13}")
    lines += ["", "Element-wise add (c = a + b), AI = 1/12 FLOP/B:",
              f"{'N':>10} {'MiB':>7} {'p50 ms':>9} {'p95 ms':>9} {'GB/s':>7} {'best':>7} {'%peak BW':>9}"]
    for r in res['add']:
        lines.append(f"{r['N']:>10} {r['mib_touched']:>7.2f} {r['p50']:>9.4f} {r['p95']:>9.4f} {r['achieved_bw'] / 1e9:>7.1f} "
                     f"{r['achieved_bw_best'] / 1e9:>7.1f} {r['pct_bw']:>9.0%}")
    lines += [f"Median DRAM-regime bandwidth (> 24 MiB): {res['add_dram_bw_median'] / 1e9:.1f} GB/s "
              f"({res['add_dram_bw_median'] / PEAK_BW:.0%} of 68.25 GB/s)", "",
              "Lab 7 CNN forward (bytes = estimate):",
              f"{'batch':>5} {'p50 ms':>8} {'GFLOP':>7} {'MB est':>7} {'AI F/B':>7} {'GFLOP/s':>8}"]
    for r in res['cnn']:
        lines.append(f"{r['batch']:>5} {r['p50']:>8.3f} {r['flops'] / 1e9:>7.3f} {r['bytes_est'] / 1e6:>7.1f} {r['ai']:>7.1f} "
                     f"{r['achieved_flops'] / 1e9:>8.1f}")
    c.write_txt(lines, 'task5_roofline.txt')
