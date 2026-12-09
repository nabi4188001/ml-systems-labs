"""
Task 6: drift detection, alerting and retraining policy demo.

Part A (offline): how sensitive is the detector? For several simulated input shifts, run the same KS + PSI test the
service runs (window of 200 requests vs the 5000-image training reference) on 50 random windows, and measure the
model's accuracy on the shifted fixed-1000 set.
Part B (live): start the real service, send 4 simulated "days" of traffic (day 1 clean, days 2-4 shifted) over HTTP,
show the service's own drift alerts in logs/, then run the daily batch job and the retraining policy on the logs.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np

LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, LAB_DIR)
from app import monitoring as mon                                       # noqa: E402
from app import preprocessing as pp                                     # noqa: E402
from app.model import load_meta, load_model, predict_proba              # noqa: E402

RESULTS = os.path.join(LAB_DIR, 'results')
LOG_DIR = os.path.join(LAB_DIR, 'logs', 'drift_demo')
HOST, PORT = '127.0.0.1', 8766
SEED = 42
DEMO_SHIFT = float(os.environ.get('DEMO_SHIFT', '0.05'))   # brightness added on days 2-4

d = np.load(os.path.join(LAB_DIR, 'data', 'regression_1000.npz'))
IMAGES = d['images'].astype(np.float32) / 255.0                # pixel space [0, 1]
LABELS = d['labels']
REF = np.load(os.path.join(LAB_DIR, 'data', 'drift_reference.npz'))['mean_intensity']
META = load_meta()
REF_ACC = META['regression_set']['accuracy']                   # accuracy of this model on the same 1000 images

SHIFTS = {
    'none': lambda x: x,
    'brightness +0.02': lambda x: np.clip(x + 0.02, 0, 1),
    'brightness +0.05': lambda x: np.clip(x + 0.05, 0, 1),
    'brightness +0.10': lambda x: np.clip(x + 0.10, 0, 1),
    'brightness +0.20': lambda x: np.clip(x + 0.20, 0, 1),
    'contrast x0.8': lambda x: x * 0.8,
    'contrast x0.6': lambda x: x * 0.6,
    'gaussian noise sd 0.10': lambda x: np.clip(x + np.random.default_rng(SEED).normal(0, 0.10, x.shape), 0, 1),
    'horizontal flip': lambda x: x[:, :, ::-1],
}


def part_a():
    model = load_model()
    rng = np.random.default_rng(SEED)
    rows = []
    for name, f in SHIFTS.items():
        x = f(IMAGES).astype(np.float32)
        feat = x.reshape(len(x), -1).mean(1)
        acc = float((predict_proba(model, pp.to_tensor(pp.normalize(x))).argmax(1).numpy() == LABELS).mean())
        tests = [mon.drift_test(REF, feat[rng.choice(len(feat), mon.WINDOW, replace=False)]) for _ in range(50)]
        rows.append({'shift': name, 'mean_intensity': float(feat.mean()), 'accuracy': acc,
                     'acc_drop_pts': 100 * (REF_ACC - acc),
                     'ks_p_median': float(np.median([t['ks_p'] for t in tests])),
                     'psi_median': float(np.median([t['psi'] for t in tests])),
                     'alert_rate': float(np.mean([t['alert'] for t in tests]))})
    return rows


def post(img):
    body = json.dumps({'image': pp.normalize(img).round(5).tolist()}).encode()
    req = urllib.request.Request(f'http://{HOST}:{PORT}/predict', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def part_b():
    shutil.rmtree(LOG_DIR, ignore_errors=True)
    os.makedirs(LOG_DIR)
    server_log = open(os.path.join(LOG_DIR, 'server.log'), 'w')
    server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app.main:app', '--host', HOST, '--port', str(PORT),
                               '--log-level', 'warning'], cwd=LAB_DIR, env=dict(os.environ, LOG_DIR=LOG_DIR),
                              stdout=server_log, stderr=subprocess.STDOUT)
    for _ in range(100):
        try:
            urllib.request.urlopen(f'http://{HOST}:{PORT}/health', timeout=1)
            break
        except Exception:
            time.sleep(0.2)
    shift = lambda x: np.clip(x + DEMO_SHIFT, 0, 1)                          # noqa: E731
    days = [('day 1', 'clean', lambda x: x)] + [(f'day {i}', f'brightness +{DEMO_SHIFT}', shift) for i in (2, 3, 4)]
    order = np.random.default_rng(SEED).permutation(len(IMAGES))
    per_day = len(IMAGES) // len(days)
    day_rows, bounds = [], []
    try:
        for k, (day, desc, f) in enumerate(days):
            idx = order[k * per_day:(k + 1) * per_day]
            start = len(mon.read_jsonl(os.path.join(LOG_DIR, 'requests.jsonl')))
            preds = [post(f(IMAGES[i]))['prediction'] for i in idx]
            bounds.append((start, start + len(idx)))
            day_rows.append({'day': day, 'traffic': desc, 'n': len(idx),
                             'accuracy': float(np.mean(np.array(preds) == LABELS[idx]))})
        live = urllib.request.urlopen(f'http://{HOST}:{PORT}/drift').read().decode()
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=20)
        server_log.close()

    # daily batch job over the request log + retraining policy
    reqs = mon.read_jsonl(os.path.join(LOG_DIR, 'requests.jsonl'))
    alerts_so_far = []
    for row, (a, b) in zip(day_rows, bounds):
        rep = mon.daily_drift(REF, reqs[a:b])
        alerts_so_far.append(rep['alert'])
        dec = mon.retraining_decision(alerts_so_far, reference_acc=REF_ACC, current_acc=row['accuracy'])
        row.update({'ks_p': rep['ks_p'], 'psi': rep['psi'], 'mean_intensity': rep['current_mean'],
                    'drift_alert': rep['alert'], 'streak': dec['drift_streak_days'], 'retrain': dec['retrain'],
                    'reasons': dec['reasons']})
    alerts = mon.read_jsonl(os.path.join(LOG_DIR, 'alerts.jsonl'))
    return day_rows, alerts, json.loads(live), len(reqs)


def main():
    a = part_a()
    days, alerts, live, n_req = part_b()

    # evidence copies (lab10/logs/ itself is not committed)
    shutil.copyfile(os.path.join(LOG_DIR, 'requests.jsonl'), os.path.join(RESULTS, 'drift_demo_requests.jsonl'))
    shutil.copyfile(os.path.join(LOG_DIR, 'alerts.jsonl'), os.path.join(RESULTS, 'drift_demo_alerts.jsonl'))
    with open(os.path.join(LOG_DIR, 'server.log')) as f:
        warn = [l for l in f if 'DRIFT ALERT' in l or 'loaded' in l]
    open(os.path.join(RESULTS, 'drift_demo_server.log'), 'w').writelines(warn)
    json.dump({'sensitivity': a, 'days': days, 'n_alerts': len(alerts), 'n_requests': n_req,
               'demo_shift': DEMO_SHIFT, 'reference_accuracy': REF_ACC},
              open(os.path.join(RESULTS, 'task6_drift.json'), 'w'), indent=2)

    first = next((i for i, r in enumerate(mon.read_jsonl(os.path.join(LOG_DIR, 'requests.jsonl')))
                  if alerts and r['time'] >= alerts[0]['time']), None)
    L = ['=== Task 6: drift detection (feature: mean pixel intensity; window 200 vs 5000 training images; '
         f'alert if KS p < {mon.KS_P_ALERT} or PSI > {mon.PSI_ALERT}) ===', '',
         f'Part A: detector sensitivity, 50 random windows of {mon.WINDOW} per shift; accuracy on fixed 1000 '
         f'(reference {REF_ACC:.4f})',
         f"{'shift':<24} {'mean int.':>9} {'acc':>7} {'drop pts':>8} {'KS p (med)':>11} {'PSI (med)':>9} "
         f"{'alert rate':>10}"]
    for r in a:
        L.append(f"{r['shift']:<24} {r['mean_intensity']:>9.4f} {r['accuracy']:>7.4f} {r['acc_drop_pts']:>8.1f} "
                 f"{r['ks_p_median']:>11.2e} {r['psi_median']:>9.3f} {100 * r['alert_rate']:>9.0f}%")
    L += ['', f'Part B: live service, {n_req} HTTP requests, 4 simulated days of {days[0]["n"]} requests '
              f'(days 2-4: brightness +{DEMO_SHIFT})',
          f'In-service alerts written to logs/alerts.jsonl: {len(alerts)}'
          + (f' (first one after request #{first})' if first is not None else ''),
          f"Live /drift at the end: KS p={live.get('ks_p', float('nan')):.2e}, PSI={live.get('psi', float('nan')):.3f}, "
          f"alert={live.get('alert')}", '',
          'Daily batch job + retraining policy (retrain if drift alert 3 consecutive days or accuracy drop > 5 pts):',
          f"{'day':<6} {'traffic':<18} {'mean int.':>9} {'KS p':>10} {'PSI':>7} {'alert':>6} {'streak':>6} "
          f"{'acc':>7} {'retrain':>8}"]
    for r in days:
        L.append(f"{r['day']:<6} {r['traffic']:<18} {r['mean_intensity']:>9.4f} {r['ks_p']:>10.2e} {r['psi']:>7.3f} "
                 f"{str(r['drift_alert']):>6} {r['streak']:>6} {r['accuracy']:>7.4f} {str(r['retrain']):>8}"
                 + (f"   <- {'; '.join(r['reasons'])}" if r['reasons'] else ''))
    text = '\n'.join(L) + '\n'
    open(os.path.join(RESULTS, 'task6_drift.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
