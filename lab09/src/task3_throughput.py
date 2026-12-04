import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

# ==========================================
# Task 3: throughput (images/s) vs batch size; where does it stop improving?
# ==========================================
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
ROUNDS = 3
GAIN_THRESHOLD = 0.10      # protocol.md §8: "stops improving" = doubling batch gives < 10% more images/s

if __name__ == "__main__":
    env = c.env_snapshot()
    c.seed_all()
    model = c.load_baseline()
    times = {b: [] for b in BATCHES}
    # ROUNDS passes over the sweep with rotated order, so slow drift is spread over all batch sizes
    for rnd in range(ROUNDS):
        order = BATCHES[rnd * 3 % len(BATCHES):] + BATCHES[:rnd * 3 % len(BATCHES)]
        for b in order:
            _, t = c.time_calls(c.pt_fn(model, b))
            times[b].append(t)
    rows = []
    for b in BATCHES:
        rp50 = np.array([np.median(t) for t in times[b]])
        s = c.stats(np.concatenate(times[b]))
        s['p50'] = float(np.median(rp50))
        rows.append({'batch': b, **s, 'round_p50': rp50.tolist(), 'ips': b / s['p50'] * 1000,
                     'ips_lo': b / rp50.max() * 1000, 'ips_hi': b / rp50.min() * 1000,
                     'ms_per_image': s['p50'] / b})
        print(f"batch {b:>3}: round p50s {np.round(rp50, 3)} -> {rows[-1]['ips']:.0f} img/s")
    for prev, cur in zip(rows, rows[1:]):
        cur['gain_vs_prev'] = cur['ips'] / prev['ips'] - 1
    stop = next((r['batch'] for r in rows[1:] if r['gain_vs_prev'] < GAIN_THRESHOLD), None)
    # the last batch that still paid off is the one before the first < 10% step
    knee = rows[[r['batch'] for r in rows].index(stop) - 1]['batch'] if stop else BATCHES[-1]
    best = max(rows, key=lambda r: r['ips'])
    # robust to a bumpy curve: smallest batch that already reaches 90% of the peak throughput
    sat90 = next(r['batch'] for r in rows if r['ips'] >= 0.9 * best['ips'])
    c.save_json({'env': env, 'rows': rows, 'batch_reaching_90pct_peak': sat90, 'first_batch_below_10pct_gain': stop, 'knee_batch': knee,
                 'best_batch': best['batch']}, 'task3_throughput.json')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    b = np.array(BATCHES)
    ips = np.array([r['ips'] for r in rows])
    ax[0].plot(b, ips, 'o-', color='#4C72B0', label='throughput (from p50)')
    ax[0].fill_between(b, [r['ips_lo'] for r in rows], [r['ips_hi'] for r in rows], alpha=.2, color='#4C72B0',
                       label=f'range over {ROUNDS} rounds')
    ax[0].axhline(ips[0], color='grey', ls=':', label='batch-1 throughput')
    ax[0].axhline(0.9 * ips.max(), color='#C44E52', ls=':', lw=.8)
    ax[0].axvline(sat90, color='#C44E52', ls='--', label=f'first batch >= 90% of peak: {sat90}')
    ax[0].set_xscale('log', base=2); ax[0].set_xticks(b); ax[0].set_xticklabels(b)
    ax[0].set_ylim(0, ips.max() * 1.35)
    ax[0].set_xlabel('batch size'); ax[0].set_ylabel('images / s'); ax[0].set_title('Throughput vs batch size')
    ax[0].legend(fontsize=8)
    ax[1].plot(b, [r['p50'] for r in rows], 'o-', label='p50 latency per call')
    ax[1].plot(b, [r['p95'] for r in rows], 's--', label='p95 latency per call')
    ax[1].set_xscale('log', base=2); ax[1].set_yscale('log'); ax[1].set_xticks(b); ax[1].set_xticklabels(b)
    ax[1].set_xlabel('batch size'); ax[1].set_ylabel('ms per call (log)'); ax[1].set_title('Latency cost of batching')
    ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(c.RESULTS_DIR, 'throughput_vs_batch.png'), dpi=130)

    lines = [f"=== Task 3: throughput vs batch, PyTorch CPU {c.THREADS} threads, {ROUNDS} rotated rounds x (10 warm-up + 100 calls), power: {env['power_source']} ===", "",
             f"{'batch':>5} {'p50 ms':>8} {'p95 ms':>8} {'ms/img':>8} {'img/s':>8} {'img/s range':>13} {'gain vs prev':>13}"]
    for r in rows:
        g = f"{r['gain_vs_prev'] * 100:+.0f}%" if 'gain_vs_prev' in r else '-'
        lines.append(f"{r['batch']:>5} {r['p50']:>8.3f} {r['p95']:>8.3f} {r['ms_per_image']:>8.4f} {r['ips']:>8.0f} {r['ips_lo']:>6.0f}-{r['ips_hi']:<6.0f} {g:>13}")
    lines += ["", f"First doubling with < {GAIN_THRESHOLD:.0%} gain: batch {stop} -> throughput stops improving after batch {knee}",
              f"Smallest batch reaching 90% of peak throughput: {sat90}",
              f"Peak throughput: {best['ips']:.0f} img/s at batch {best['batch']} ({best['ips'] / rows[0]['ips']:.1f}x batch 1)"]
    c.write_txt(lines, 'task3_throughput.txt')
