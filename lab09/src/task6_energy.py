import os
import time
import logging
import torch
import common as c
from codecarbon import OfflineEmissionsTracker
from codecarbon.core import powermetrics, cpu

# ==========================================
# Task 6: energy and carbon of one training run and one inference run (CodeCarbon, offline, Poland grid)
#   Training  = the Lab 7 baseline recipe: BigCNN, 8 epochs, Adam 1e-3, batch 128, on MPS (as in Lab 7)
#   Inference = 10,000 Fashion-MNIST test images, one at a time (batch 1), PyTorch CPU, 8 threads
# ==========================================
COUNTRY = 'POL'
EPOCHS, LR = 8, 1e-3

def tracked(name, fn):
    tr = OfflineEmissionsTracker(country_iso_code=COUNTRY, project_name=f'lab09_{name}', measure_power_secs=1,
                                 output_dir=c.RESULTS_DIR, output_file='codecarbon_emissions.csv',
                                 log_level='error', tracking_mode='machine')
    tr.start()
    t0 = time.perf_counter()
    extra = fn()
    wall = time.perf_counter() - t0
    tr.stop()
    d = tr.final_emissions_data
    out = {'name': name, 'wall_s': wall, 'duration_s': d.duration, 'energy_kwh': d.energy_consumed,
           'cpu_kwh': d.cpu_energy, 'gpu_kwh': d.gpu_energy, 'ram_kwh': d.ram_energy,
           'cpu_power_w': d.cpu_power, 'gpu_power_w': d.gpu_power, 'ram_power_w': d.ram_power,
           'emissions_kg': d.emissions, 'emissions_rate_kg_s': d.emissions_rate, 'country': d.country_name,
           'cpu_model': d.cpu_model, 'gpu_model': d.gpu_model, 'pue': d.pue, **(extra or {})}
    out['grid_intensity_g_per_kwh'] = d.emissions / d.energy_consumed * 1000 if d.energy_consumed else None
    return out

def train_run(data):
    c.seed_all()
    model = c.lab7.BigCNN()
    hist, train_s = c.lab7.train(model, data, EPOCHS, LR, tag='lab9-energy')
    acc, _ = c.lab7.evaluate(model, *data['test'])
    torch.save(model.state_dict(), os.path.join(c.CKPT_DIR, 'baseline_energy_run.pt'))
    return {'device': str(c.lab7.TRAIN_DEVICE), 'epochs': EPOCHS, 'test_acc': acc, 'images': EPOCHS * len(data['train'][0])}

def infer_run(data):
    model = c.load_baseline()
    x, y = data['test']
    correct = 0
    with torch.inference_mode():
        for i in range(len(x)):
            correct += int(model(x[i:i + 1]).argmax(1).item() == y[i].item())
    return {'device': 'cpu', 'images': len(x), 'test_acc': correct / len(x)}

if __name__ == "__main__":
    logging.getLogger('codecarbon').setLevel(logging.ERROR)
    env = c.env_snapshot()
    method = 'powermetrics (measured)' if powermetrics.is_powermetrics_available() else \
        f'constant TDP model ({cpu.TDP().model}, TDP {cpu.TDP().tdp} W) - powermetrics needs root'
    data = c.lab7.load_data()
    time.sleep(10)                         # let the CPU settle after data loading
    train = tracked('training', lambda: train_run(data))
    time.sleep(10)
    infer = tracked('inference', lambda: infer_run(data))
    for r in (train, infer):
        r['wh_per_1k_images'] = r['energy_kwh'] * 1000 / r['images'] * 1000
        r['mg_co2_per_1k_images'] = r['emissions_kg'] * 1e6 / r['images'] * 1000
    res = {'env': env, 'codecarbon_cpu_method': method, 'training': train, 'inference': infer,
           'train_over_infer_energy': train['energy_kwh'] / infer['energy_kwh'],
           'inference_runs_to_match_training': train['energy_kwh'] / infer['energy_kwh']}
    c.save_json(res, 'task6_energy.json')

    lines = [f"=== Task 6: CodeCarbon {__import__('codecarbon').__version__}, offline, country {COUNTRY}, power: {env['power_source']} ===",
             f"CPU power method: {method}", "",
             f"{'Run':<10} {'device':>7} {'time s':>7} {'CPU W':>6} {'GPU W':>6} {'RAM W':>6} {'energy Wh':>10} {'gCO2eq':>8} {'Wh/1k img':>10} {'acc':>7}"]
    for r in (train, infer):
        lines.append(f"{r['name']:<10} {r['device']:>7} {r['duration_s']:>7.1f} {r['cpu_power_w']:>6.1f} {r['gpu_power_w']:>6.1f} "
                     f"{r['ram_power_w']:>6.1f} {r['energy_kwh'] * 1000:>10.3f} {r['emissions_kg'] * 1000:>8.3f} "
                     f"{r['wh_per_1k_images']:>10.4f} {r['test_acc']:>7.2%}")
    lines += ["", f"Grid carbon intensity used: {train['grid_intensity_g_per_kwh']:.0f} gCO2eq/kWh ({train['country']})",
              f"One training run = {res['train_over_infer_energy']:.0f} x the energy of one 10k-image inference run "
              f"(= {res['train_over_infer_energy'] * 10_000:,.0f} single-image predictions)"]
    c.write_txt(lines, 'task6_energy.txt')
