import torch
import torch.nn as nn
import common as c

# ==========================================
# Task 2: Post-training dynamic quantization
# Weights of nn.Linear layers are stored as int8; activations are quantized on the fly per batch.
# PyTorch's dynamic quantization supports Linear/LSTM/GRU only, so the conv layers stay fp32.
# ==========================================
def dynamic_quant(model):
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

if __name__ == "__main__":
    data = c.lab7.load_data()
    fp32 = c.load_baseline()
    dq = dynamic_quant(c.load_baseline())

    rows = []
    for name, m in [('Baseline fp32', fp32), ('Dynamic int8 (Linear)', dq)]:
        r = {'model': name, 'acc': c.evaluate_cpu(m, data), 'size_bytes': c.size_bytes(m)}
        r.update(c.latencies(m))
        rows.append(r)
        print(r)

    c.save_json({'backend': c.BACKEND, 'torch': torch.__version__, 'rows': rows}, 'task2_dynamic_quant.json')
    lines = [f"=== Task 2: Dynamic PTQ (backend = {c.BACKEND}, torch {torch.__version__}) ===", "",
             f"{'Model':<24} {'Test acc':>8} {'Size MiB':>9} {'b1 ms':>7} {'b1 1thr':>8} {'b256 ms':>8}"]
    for r in rows:
        lines.append(f"{r['model']:<24} {r['acc']:>8.2%} {r['size_bytes'] / 2**20:>9.2f} {r['b1_ms']:>7.3f} "
                     f"{r['b1_1thread_ms']:>8.3f} {r['b256_ms']:>8.1f}")
    c.write_txt(lines, 'task2_dynamic_quant.txt')
