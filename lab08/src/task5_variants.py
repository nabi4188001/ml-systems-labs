import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c
from task2_dynamic_quant import dynamic_quant
from task3_static_quant import static_quant, calibration_set

# ==========================================
# Task 5: Combine pruning / distillation with quantization, one table, accuracy vs latency and size.
# "Pruned" = Lab 7 structured 50% filters (the pruned model that was actually faster).
# "+quant" = static int8 PTQ (Task 3 procedure, same 500 calibration images), which quantizes conv and linear.
# All variants are measured back to back in one process so the latencies are comparable.
# ==========================================
if __name__ == "__main__":
    data = c.lab7.load_data()
    calib = calibration_set(data)
    base, pruned, distilled = c.load_baseline(), c.load_pruned(), c.load_distilled()
    variants = [
        ('Baseline fp32', base),
        ('Pruned (structured 50%)', pruned),
        ('Distilled student', distilled),
        ('Dynamic quant (baseline)', dynamic_quant(c.load_baseline())),
        ('Static quant (baseline)', static_quant(base, calib)),
        ('Pruned + static quant', static_quant(pruned, calib)),
        ('Distilled + static quant', static_quant(distilled, calib)),
    ]
    rows = []
    for name, m in variants:
        r = {'model': name, 'acc': c.evaluate_cpu(m, data), 'size_bytes': c.size_bytes(m)}
        r.update(c.latencies(m))
        rows.append(r)
        print(f"{name:<26} acc {r['acc']:.4f} | {r['size_bytes'] / 2**20:.2f} MiB | b1 {r['b1_ms']:.3f} ms | "
              f"b256 {r['b256_ms']:.1f} ms")
    c.save_json({'backend': c.BACKEND, 'rows': rows}, 'task5_variants.json')

    b = rows[0]
    lines = [f"=== Task 5: Variant comparison (CPU, backend = {c.BACKEND}) ===", "",
             f"{'Model':<26} {'Test acc':>8} {'Size MiB':>9} {'Size x':>7} {'b1 ms':>7} {'b1 1thr':>8} "
             f"{'b256 ms':>8} {'Speed-up b256':>13}"]
    for r in rows:
        lines.append(f"{r['model']:<26} {r['acc']:>8.2%} {r['size_bytes'] / 2**20:>9.2f} "
                     f"{b['size_bytes'] / r['size_bytes']:>6.1f}x {r['b1_ms']:>7.3f} {r['b1_1thread_ms']:>8.3f} "
                     f"{r['b256_ms']:>8.1f} {b['b256_ms'] / r['b256_ms']:>12.2f}x")
    c.write_txt(lines, 'task5_variants.txt')

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    markers = ['o', 's', '^', 'D', 'P', 'X', '*']
    for (key, xlabel), ax in zip([('b256_ms', 'CPU latency, batch 256 (ms)'),
                                  ('b1_1thread_ms', 'CPU latency, batch 1, 1 thread (ms)'),
                                  ('size_bytes', 'Size on disk (MiB)')], axes):
        for r, mk in zip(rows, markers):
            x = r[key] / 2**20 if key == 'size_bytes' else r[key]
            ax.scatter(x, r['acc'] * 100, marker=mk, s=70, label=r['model'])
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Test accuracy (%)')
        ax.grid(alpha=0.3)
    axes[2].set_xscale('log')
    axes[0].legend(fontsize=8, loc='lower right')
    plt.suptitle('Accuracy vs latency and size (Fashion-MNIST, Apple M1 CPU)')
    plt.tight_layout()
    plt.savefig(os.path.join(c.RESULTS_DIR, 'variants_tradeoff.png'), dpi=150)
