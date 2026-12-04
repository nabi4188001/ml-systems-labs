import os
import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

# ==========================================
# Task 7: PyTorch vs ONNX Runtime under the same protocol.
# 10 interleaved blocks (PT, ORT, PT, ORT, ...) of 10 warm-up + 100 timed calls, same input, same thread count.
# Run-to-run variation = spread of the 10 block medians. Difference called real only if the 95% bootstrap CI
# of (median ORT - median PT) excludes 0 AND |difference| > the run-to-run spread of both runtimes.
# ==========================================
BATCHES = [1, 128]
N_BOOT = 10_000

def boot_ci(a, b, rng):
    """95% CI of median(b) - median(a), resampling the block medians."""
    d = [np.median(rng.choice(b, len(b))) - np.median(rng.choice(a, len(a))) for _ in range(N_BOOT)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

if __name__ == "__main__":
    env = c.env_snapshot()
    c.seed_all()
    rng = np.random.default_rng(c.SEED)
    model, sess = c.load_baseline(), c.ort_session()
    res = {'env': env, 'batches': {}}
    for b in BATCHES:
        fns = {'PyTorch': c.pt_fn(model, b), 'ONNX Runtime': c.ort_fn(sess, b)}
        raw = {k: [] for k in fns}
        for blk in range(c.BLOCKS):
            order = list(fns) if blk % 2 == 0 else list(fns)[::-1]
            for k in order:
                _, t = c.time_calls(fns[k])
                raw[k].append(t.tolist())
        med = {k: np.array([np.median(t) for t in raw[k]]) for k in fns}
        pt, ox = med['PyTorch'], med['ONNX Runtime']
        diff = float(np.median(ox) - np.median(pt))
        ci = boot_ci(pt, ox, rng)
        spread = {k: float(med[k].max() - med[k].min()) for k in fns}
        p = float(mannwhitneyu(pt, ox, alternative='two-sided').pvalue)
        real = (ci[0] > 0 or ci[1] < 0) and abs(diff) > max(spread.values())
        res['batches'][str(b)] = {
            'raw_ms': raw, 'block_medians': {k: med[k].tolist() for k in fns},
            'pooled': {k: c.stats(np.concatenate(raw[k])) for k in fns}, 'diff_ms': diff,
            'rel_diff': diff / float(np.median(pt)), 'ci95_ms': ci, 'run_to_run_spread_ms': spread,
            'cv_block_medians': {k: float(med[k].std(ddof=1) / med[k].mean()) for k in fns},
            'mannwhitney_p': p, 'difference_exceeds_variation': bool(real)}
        print(f"batch {b}: PT {np.median(pt):.3f} ms, ORT {np.median(ox):.3f} ms, diff {diff:+.3f} ms CI {ci}, real={real}")
    c.save_json(res, 'task7_pt_vs_ort.json')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for i, b in enumerate(BATCHES):
        r = res['batches'][str(b)]
        for j, (k, col) in enumerate([('PyTorch', '#4C72B0'), ('ONNX Runtime', '#DD8452')]):
            m = r['block_medians'][k]
            ax[i].boxplot([np.concatenate(r['raw_ms'][k])], positions=[j], widths=.5, showfliers=False)
            ax[i].scatter(j + np.linspace(-.15, .15, len(m)), m, color=col, zorder=3, s=22, label=f'{k}: block medians')
        ax[i].set_xticks([0, 1]); ax[i].set_xticklabels(['PyTorch', 'ONNX Runtime'])
        ax[i].set_ylabel('ms per call'); ax[i].legend(fontsize=7)
        ax[i].set_title(f"batch {b}: diff {r['diff_ms']:+.3f} ms, 95% CI [{r['ci95_ms'][0]:+.3f}, {r['ci95_ms'][1]:+.3f}]\n"
                        f"{'exceeds' if r['difference_exceeds_variation'] else 'within'} run-to-run variation", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(c.RESULTS_DIR, 'pt_vs_ort.png'), dpi=130)

    lines = [f"=== Task 7: PyTorch {env['torch']} vs ONNX Runtime {env['onnxruntime']} (CPU EP), {c.THREADS} threads, "
             f"{c.BLOCKS} interleaved blocks x ({c.WARMUP} warm-up + {c.REPEATS}), power: {env['power_source']} ===", ""]
    for b in BATCHES:
        r = res['batches'][str(b)]
        lines += [f"Batch {b}:", f"{'runtime':<13} {'p50':>8} {'p95':>8} {'p99':>8} {'block-median range':>22} {'CV':>6}"]
        for k in ['PyTorch', 'ONNX Runtime']:
            s, m = r['pooled'][k], r['block_medians'][k]
            lines.append(f"{k:<13} {s['p50']:>8.3f} {s['p95']:>8.3f} {s['p99']:>8.3f} {min(m):>10.3f} - {max(m):<9.3f} "
                         f"{r['cv_block_medians'][k]:>6.1%}")
        lines += [f"ORT - PT (median of block medians): {r['diff_ms']:+.3f} ms ({r['rel_diff']:+.1%}), "
                  f"95% bootstrap CI [{r['ci95_ms'][0]:+.3f}, {r['ci95_ms'][1]:+.3f}] ms, Mann-Whitney p = {r['mannwhitney_p']:.2g}",
                  f"Largest run-to-run spread: {max(r['run_to_run_spread_ms'].values()):.3f} ms -> difference "
                  f"{'EXCEEDS' if r['difference_exceeds_variation'] else 'does NOT exceed'} run-to-run variation", ""]
    c.write_txt(lines, 'task7_pt_vs_ort.txt')
