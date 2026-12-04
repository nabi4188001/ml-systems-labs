import os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

# ==========================================
# Task 1: Quantize one weight tensor by hand (symmetric, zero-point 0)
#   scale = max|W| / qmax,  q = clamp(round(W / scale), -qmax, qmax),  W_hat = q * scale
#   qmax = 2^(b-1) - 1  ->  127 (8-bit), 7 (4-bit), 1 (2-bit)
# Per-tensor: one scale for the whole tensor. Per-channel: one scale per output channel (dim 0).
# ==========================================
BITS = [8, 4, 2]

def quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        max_abs = w.abs().reshape(w.shape[0], -1).max(dim=1).values
        scale = (max_abs / qmax).reshape(-1, *[1] * (w.dim() - 1))
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale

def dequantize(q, scale):
    return q.float() * scale

def analyse(name, w):
    rows = []
    signal = w.pow(2).mean().item()
    for bits in BITS:
        for per_channel in [False, True]:
            q, scale = quantize(w, bits, per_channel)
            w_hat = dequantize(q, scale)
            mse = (w - w_hat).pow(2).mean().item()
            rows.append({'tensor': name, 'bits': bits, 'scheme': 'per-channel' if per_channel else 'per-tensor',
                         'mse': mse, 'sqnr_db': 10 * torch.log10(torch.tensor(signal / mse)).item(),
                         'max_abs_err': (w - w_hat).abs().max().item(),
                         'zero_frac': (q == 0).float().mean().item(),
                         'levels_used': int(torch.unique(q).numel()),
                         'scale': float(scale) if not per_channel else None})
    return rows

if __name__ == "__main__":
    model = c.load_baseline()
    tensors = {'fc1.weight': model.fc1.weight.detach(), 'conv4.weight': model.conv4.weight.detach()}
    rows = []
    for name, w in tensors.items():
        rows += analyse(name, w)

    # Example of the int8 round trip on the first 5 weights of fc1 (evidence for the "map to int8, map back" step)
    w = tensors['fc1.weight']
    q, s = quantize(w, 8, False)
    example = {'w': w.flatten()[:5].tolist(), 'q': q.flatten()[:5].tolist(),
               'w_hat': dequantize(q, s).flatten()[:5].tolist(), 'scale': float(s)}

    # Spread of per-channel ranges: why per-channel helps
    ch_max = {n: t.abs().reshape(t.shape[0], -1).max(1).values for n, t in tensors.items()}
    spread = {n: {'min': v.min().item(), 'median': v.median().item(), 'max': v.max().item()} for n, v in ch_max.items()}

    c.save_json({'rows': rows, 'example_int8': example, 'channel_max_abs': spread}, 'task1_manual_quant.json')

    lines = ["=== Task 1: Manual symmetric quantization (zero-point 0) ===", ""]
    for n, t in tensors.items():
        lines.append(f"{n}: shape {tuple(t.shape)}, max|W| = {t.abs().max():.4f}, per-channel max|W| "
                     f"min/median/max = {spread[n]['min']:.4f}/{spread[n]['median']:.4f}/{spread[n]['max']:.4f}")
    lines.append(f"\nint8 example (fc1, per-tensor, scale = max|W|/127 = {example['scale']:.6f}):")
    lines.append(f"  W     = {[round(v, 5) for v in example['w']]}")
    lines.append(f"  q     = {example['q']}")
    lines.append(f"  W_hat = {[round(v, 5) for v in example['w_hat']]}")
    lines.append("")
    lines.append(f"{'Tensor':<13} {'Bits':>4} {'Scheme':<12} {'MSE':>11} {'SQNR dB':>8} {'Max err':>9} {'Zeros':>7} {'Levels':>6}")
    for r in rows:
        lines.append(f"{r['tensor']:<13} {r['bits']:>4} {r['scheme']:<12} {r['mse']:>11.3e} {r['sqnr_db']:>8.2f} "
                     f"{r['max_abs_err']:>9.5f} {r['zero_frac']:>7.1%} {r['levels_used']:>6}")
    c.write_txt(lines, 'task1_manual_quant.txt')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, tensors):
        for scheme, mk in [('per-tensor', 'o-'), ('per-channel', 's--')]:
            pts = [r for r in rows if r['tensor'] == name and r['scheme'] == scheme]
            ax.semilogy([r['bits'] for r in pts], [r['mse'] for r in pts], mk, label=scheme)
        ax.set_xticks(BITS)
        ax.set_xlabel('Bits')
        ax.set_ylabel('MSE (log scale)')
        ax.set_title(f'{name} {tuple(tensors[name].shape)}')
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(c.RESULTS_DIR, 'manual_quant_mse.png'), dpi=150)
