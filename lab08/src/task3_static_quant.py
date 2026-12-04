import copy
import torch
import common as c
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

# ==========================================
# Task 3: Post-training static quantization (FX graph mode)
# prepare_fx fuses conv+relu / linear+relu and inserts observers; calibration runs fp32 data through
# the observers to record activation ranges; convert_fx replaces every layer with an int8 kernel
# (weights per-channel, activations per-tensor with the calibrated scale/zero-point).
# FX mode is used because the Lab 7 models call F.relu / F.max_pool2d functionally,
# which eager-mode fusion cannot see.
# ==========================================
N_CALIB = 500
CALIB_BATCH = 100

def calibration_set(data, n=N_CALIB, seed=0):
    x_tr = data['train'][0]
    idx = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(seed))[:n]
    return x_tr[idx]

def static_quant(model, calib_x):
    model = copy.deepcopy(model).eval().cpu()
    qconfig_mapping = get_default_qconfig_mapping(c.BACKEND)
    prepared = prepare_fx(model, qconfig_mapping, example_inputs=(calib_x[:1],))
    with torch.inference_mode():
        for i in range(0, len(calib_x), CALIB_BATCH):
            prepared(calib_x[i:i + CALIB_BATCH])
    return convert_fx(prepared)

if __name__ == "__main__":
    data = c.lab7.load_data()
    fp32 = c.load_baseline()
    calib = calibration_set(data)

    rows = []
    sq = static_quant(fp32, calib)
    for name, m in [('Baseline fp32', fp32), ('Static int8 (500 train imgs)', sq)]:
        r = {'model': name, 'acc': c.evaluate_cpu(m, data), 'size_bytes': c.size_bytes(m)}
        r.update(c.latencies(m))
        rows.append(r)
        print(r)

    # Why calibration data must be representative: same procedure, three different calibration sets.
    x_tr = data['train'][0]
    bad_sets = {
        'Gaussian noise (500)': torch.randn(N_CALIB, 1, 28, 28),
        'One class only (500 x "trouser")': x_tr[data['train'][1] == 1][:N_CALIB],
        'All-zero (background) images': torch.full((N_CALIB, 1, 28, 28), -c.lab7.MEAN / c.lab7.STD),
    }
    calib_rows = [{'calibration': '500 random train images', 'acc': rows[1]['acc']}]
    for name, x in bad_sets.items():
        calib_rows.append({'calibration': name, 'acc': c.evaluate_cpu(static_quant(fp32, x), data)})
    # Seed-to-seed spread of the representative calibration (does it matter WHICH 500 images?)
    seed_accs = [c.evaluate_cpu(static_quant(fp32, calibration_set(data, seed=s)), data) for s in [1, 2, 3, 4]]
    for r in calib_rows:
        print(r)

    c.save_json({'backend': c.BACKEND, 'n_calib': N_CALIB, 'rows': rows, 'calibration_study': calib_rows,
                 'other_seed_accs': seed_accs}, 'task3_static_quant.json')
    lines = [f"=== Task 3: Static PTQ (FX, backend = {c.BACKEND}, calibration = {N_CALIB} random train images) ===", "",
             f"{'Model':<30} {'Test acc':>8} {'Size MiB':>9} {'b1 ms':>7} {'b1 1thr':>8} {'b256 ms':>8}"]
    for r in rows:
        lines.append(f"{r['model']:<30} {r['acc']:>8.2%} {r['size_bytes'] / 2**20:>9.2f} {r['b1_ms']:>7.3f} "
                     f"{r['b1_1thread_ms']:>8.3f} {r['b256_ms']:>8.1f}")
    lines += ["", "Calibration set study (same model, same procedure):"]
    for r in calib_rows:
        lines.append(f"  {r['calibration']:<36} {r['acc']:.2%}")
    lines.append(f"  4 other random 500-image subsets: {', '.join(f'{a:.2%}' for a in seed_accs)}")
    c.write_txt(lines, 'task3_static_quant.txt')
