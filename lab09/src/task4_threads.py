import os
import sys
import json
import subprocess
import numpy as np

# ==========================================
# Task 4: CPU thread scaling [1, 2, 4, 8, max] vs ideal linear speedup
#
# IMPORTANT (found while doing this lab): in PyTorch 2.3.1 on macOS the intra-op pool is sized by the thread
# count in force at the FIRST parallel op. Calling torch.set_num_threads(k) later in the same process has
# (almost) no effect: "1 then 8" stays at ~1-thread speed, "8 then 2" stays at ~8-thread speed. So every
# (thread count, batch, round) point runs in its own fresh process that sets the thread count before any work.
#
# On the M1, max = os.cpu_count() = 8 (4 P + 4 E cores), so "8" and "max" are the same setting; both are
# measured anyway and the gap between them is a free run-to-run check.
# ==========================================
SETTINGS = [('1', 1), ('2', 2), ('4', 4), ('8', 8), (f'max ({os.cpu_count()})', os.cpu_count())]
BATCHES = [1, 128]
ROUNDS = 3

def child(threads, batch):
    import torch
    torch.set_num_threads(threads)            # before the first op -> takes effect
    import common as c
    torch.set_num_threads(threads)            # common.py sets 8 on import; nothing has run yet, so reset is safe
    c.seed_all()
    model = c.load_baseline()
    _, t = c.time_calls(c.pt_fn(model, batch))
    print(json.dumps({'threads_seen': torch.get_num_threads(), 'ms': t.tolist()}))

if __name__ == "__main__" and '--child' in sys.argv:
    child(int(sys.argv[2]), int(sys.argv[3]))
    sys.exit(0)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

def run_point(threads, batch):
    out = subprocess.run([sys.executable, os.path.abspath(__file__), '--child', str(threads), str(batch)],
                         capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r['threads_seen'] == threads, r['threads_seen']
    return np.array(r['ms'])

if __name__ == "__main__":
    env = c.env_snapshot()
    res = {'env': env, 'p_cores': env['p_cores'], 'e_cores': env['e_cores'], 'method': 'fresh process per point',
           'rounds': ROUNDS, 'batches': {}}
    for b in BATCHES:
        times = {label: [] for label, _ in SETTINGS}
        # ROUNDS passes over the sweep, order rotated each round, so drift (heat, battery, background load)
        # is spread over all settings instead of hitting one of them
        for rnd in range(ROUNDS):
            order = SETTINGS[rnd % len(SETTINGS):] + SETTINGS[:rnd % len(SETTINGS)]
            for label, k in order:
                times[label].append(run_point(k, b))
                print(f"batch {b}, round {rnd + 1}, threads {label}: p50 {np.median(times[label][-1]):.3f} ms")
        rows = []
        for label, k in SETTINGS:
            rp50 = [float(np.median(t)) for t in times[label]]
            rows.append({'label': label, 'threads': k, **c.stats(np.concatenate(times[label])),
                         'p50': float(np.median(rp50)), 'round_p50': rp50})
        base = rows[0]['p50']
        for r in rows:
            r['speedup'] = base / r['p50']
            r['speedup_range'] = [min(rows[0]['round_p50']) / max(r['round_p50']),
                                  max(rows[0]['round_p50']) / min(r['round_p50'])]
            r['efficiency'] = r['speedup'] / r['threads']
        res['batches'][str(b)] = rows
    c.save_json(res, 'task4_threads.json')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ks = np.array([1, 2, 4, 8])
    ax[0].plot(ks, ks, 'k:', label='ideal linear')
    for b, col in zip(BATCHES, ['#4C72B0', '#DD8452']):
        rows = res['batches'][str(b)]
        sp = np.array([r['speedup'] for r in rows[:4]])
        ax[0].errorbar(ks, sp, yerr=np.abs(np.array([r['speedup_range'] for r in rows[:4]]).T - sp),
                       fmt='o-', color=col, capsize=3, label=f'batch {b} (bar = range over {ROUNDS} rounds)')
        ax[0].plot(rows[4]['threads'], rows[4]['speedup'], 'x', color=col, ms=10, mew=2)
        ax[1].errorbar(np.arange(5) + (0.1 if b == 128 else -0.1), [r['p50'] / rows[0]['p50'] for r in rows],
                       yerr=[[0] * 5, [(r['p95'] - r['p50']) / rows[0]['p50'] for r in rows]], fmt='o',
                       color=col, capsize=3, label=f'batch {b} (p50, bar to p95)')
    ax[0].axvline(int(env['p_cores'] or 4), color='grey', ls='--', lw=.8, label='# performance cores')
    ax[0].set_xscale('log', base=2); ax[0].set_yscale('log', base=2)
    ax[0].set_xticks(ks); ax[0].set_xticklabels(ks); ax[0].set_yticks([0.5, 1, 2, 4, 8]); ax[0].set_yticklabels([0.5, 1, 2, 4, 8])
    ax[0].set_xlabel('threads'); ax[0].set_ylabel('speedup vs 1 thread (p50)')
    ax[0].set_title('Thread scaling (x = "max" setting), fresh process per point'); ax[0].legend(fontsize=8)
    ax[1].set_xticks(range(5)); ax[1].set_xticklabels([s[0] for s in SETTINGS])
    ax[1].set_xlabel('threads'); ax[1].set_ylabel('latency relative to 1 thread')
    ax[1].set_title('Normalized latency'); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(c.RESULTS_DIR, 'thread_scaling.png'), dpi=130)

    lines = [f"=== Task 4: thread scaling, fresh process per point, {ROUNDS} rotated rounds x (10 warm-up + 100), "
             f"PyTorch CPU, {env['cpu']} ({env['p_cores']}P + {env['e_cores']}E), power: {env['power_source']} ===", ""]
    for b in BATCHES:
        lines += [f"Batch {b}:", f"{'threads':>8} {'p50 ms':>8} {'p95 ms':>8} {'speedup':>8} {'range':>12} {'ideal':>6} "
                                 f"{'efficiency':>10}  round p50s (ms)"]
        for r in res['batches'][str(b)]:
            lines.append(f"{r['label']:>8} {r['p50']:>8.3f} {r['p95']:>8.3f} {r['speedup']:>8.2f} "
                         f"{r['speedup_range'][0]:>5.2f}-{r['speedup_range'][1]:<6.2f} {r['threads']:>6} "
                         f"{r['efficiency']:>10.0%}  " + ", ".join(f"{x:.3f}" for x in r['round_p50']))
        lines.append("")
    c.write_txt(lines, 'task4_threads.txt')
