import time
T_START = time.perf_counter()          # before heavy imports: used for the cold-start breakdown
import os
import sys
import json
import subprocess
import numpy as np

# ==========================================
# Task 2: single-sample latency p50/p95/p99, histogram, cold-start effects
# ==========================================
N_COLD = 5          # fresh processes for the cold-start test

def cold_child():
    """Runs in a fresh process: import -> load -> first calls with NO warm-up."""
    t0 = time.perf_counter()
    import torch
    import common as c
    t_import = time.perf_counter() - t0
    t1 = time.perf_counter()
    model = c.load_baseline()
    t_load = time.perf_counter() - t1
    fn = c.pt_fn(model, 1)
    first, _ = c.time_calls(fn, warmup=c.WARMUP + c.REPEATS, repeats=0)   # all 110 calls, none skipped
    print(json.dumps({'import_s': t_import, 'load_s': t_load, 'calls_ms': first.tolist(),
                      'process_to_first_result_s': time.perf_counter() - T_START}))

if __name__ == "__main__" and '--cold' in sys.argv:
    cold_child()
    sys.exit(0)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

if __name__ == "__main__":
    env = c.env_snapshot()
    c.save_json(env, 'env.json')

    # ---- Cold start: 5 fresh processes ----
    cold = []
    for i in range(N_COLD):
        t0 = time.perf_counter()
        out = subprocess.run([sys.executable, os.path.abspath(__file__), '--cold'], capture_output=True, text=True,
                             cwd=os.path.dirname(os.path.abspath(__file__)))
        r = json.loads(out.stdout.strip().splitlines()[-1])
        r['wall_s'] = time.perf_counter() - t0
        cold.append(r)
        print(f"cold run {i + 1}: import {r['import_s']:.2f}s, load {r['load_s'] * 1000:.0f} ms, "
              f"call1 {r['calls_ms'][0]:.2f} ms, call2 {r['calls_ms'][1]:.2f} ms")
        time.sleep(2)

    # ---- Warm latency: 10 blocks x (10 warm-up + 100 timed) in this process ----
    c.seed_all()
    model = c.load_baseline()
    fn = c.pt_fn(model, 1)
    blocks_w, blocks_t = [], []
    for b in range(c.BLOCKS):
        w, t = c.time_calls(fn)
        blocks_w.append(w.tolist()); blocks_t.append(t.tolist())
    all_t = np.concatenate(blocks_t)
    first_block = c.stats(blocks_t[0])
    pooled = c.stats(all_t)
    block_p50 = [float(np.median(t)) for t in blocks_t]
    block_p99 = [float(np.percentile(t, 99)) for t in blocks_t]

    calls = np.array([r['calls_ms'] for r in cold])           # 5 x 110
    steady = float(np.median(calls[:, 20:]))
    # first call index after which a fresh process stays within 1.5x of its own steady-state median
    settle = [int(np.argmax(np.array([np.all(row[k:k + 10] < 1.5 * np.median(row[20:])) for k in range(100)])))
              for row in calls]
    res = {'env': env, 'protocol': {'warmup': c.WARMUP, 'repeats': c.REPEATS, 'blocks': c.BLOCKS, 'seed': c.SEED,
                                    'threads': c.THREADS},
           'first_block': first_block, 'pooled_1000': pooled, 'block_p50': block_p50, 'block_p99': block_p99,
           'warmup_ms_block1': blocks_w[0], 'timed_ms': blocks_t, 'cold': cold,
           'cold_first_call_ms': calls[:, 0].tolist(), 'cold_steady_median_ms': steady, 'cold_settle_call': settle}
    c.save_json(res, 'task2_latency.json')

    # ---- Plots ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    hi = np.percentile(all_t, 99.5)
    ax[0].hist(all_t[all_t <= hi], bins=80, color='#4C72B0', alpha=.85)
    for q, col in [('p50', 'k'), ('p95', '#DD8452'), ('p99', '#C44E52')]:
        ax[0].axvline(pooled[q], color=col, ls='--', label=f"{q} = {pooled[q]:.3f} ms")
    ax[0].set_xlabel('latency per call (ms)'); ax[0].set_ylabel('count')
    ax[0].set_title(f'Batch-1 latency, 10 blocks x 100 calls (after warm-up)\n'
                    f'{int((all_t > hi).sum())} calls > {hi:.2f} ms not drawn (max {pooled["max"]:.2f} ms)')
    ax[0].legend()
    for i, row in enumerate(calls):
        ax[1].plot(np.arange(1, 31), row[:30], marker='o', ms=3, lw=1, label=f'fresh process {i + 1}')
    ax[1].axhline(pooled['p50'], color='k', ls='--', label=f'warm p50 {pooled["p50"]:.3f} ms')
    ax[1].set_yscale('log'); ax[1].set_xlabel('call number in a fresh process (no warm-up)')
    ax[1].set_ylabel('latency (ms, log)'); ax[1].set_title('Cold start: first 30 calls')
    ax[1].axvspan(0.5, c.WARMUP + 0.5, color='grey', alpha=.12, label='calls the protocol discards')
    ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(c.RESULTS_DIR, 'latency_hist_coldstart.png'), dpi=130)

    lines = [f"=== Task 2: batch-1 latency, PyTorch {env['torch']} CPU, {c.THREADS} threads, power: {env['power_source']} ===", "",
             f"{'Series':<28} {'n':>5} {'p50':>7} {'p95':>7} {'p99':>7} {'mean':>7} {'std':>7} {'min':>7} {'max':>7}  (ms)"]
    for name, s in [('Protocol run (block 1)', first_block), ('Pooled 10 blocks', pooled)]:
        lines.append(f"{name:<28} {s['n']:>5} {s['p50']:>7.3f} {s['p95']:>7.3f} {s['p99']:>7.3f} {s['mean']:>7.3f} "
                     f"{s['std']:>7.3f} {s['min']:>7.3f} {s['max']:>7.3f}")
    lines += ["", f"Block p50 range: {min(block_p50):.3f} - {max(block_p50):.3f} ms; block p99 range: "
                  f"{min(block_p99):.3f} - {max(block_p99):.3f} ms",
              f"Warm-up calls of block 1 (ms): " + ", ".join(f"{x:.2f}" for x in blocks_w[0]), "",
              "Cold start (5 fresh processes):",
              f"{'run':>4} {'import s':>9} {'load ms':>8} {'call1 ms':>9} {'call2 ms':>9} {'call3 ms':>9} {'settled after':>14}"]
    for i, (r, s) in enumerate(zip(cold, settle)):
        lines.append(f"{i + 1:>4} {r['import_s']:>9.2f} {r['load_s'] * 1000:>8.1f} {r['calls_ms'][0]:>9.2f} "
                     f"{r['calls_ms'][1]:>9.2f} {r['calls_ms'][2]:>9.2f} {s:>9} calls")
    lines.append(f"First call / warm p50: {np.median(calls[:, 0]) / pooled['p50']:.1f}x (median over 5 processes)")
    c.write_txt(lines, 'task2_latency.txt')
