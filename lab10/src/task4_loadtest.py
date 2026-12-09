"""
Task 4: online load test with Locust at concurrency 1, 10, 50, 100 and comparison with Lab 9 offline latency.

Starts the service (uvicorn, 1 worker, as deployed) in a subprocess with its own log directory, waits for /health,
then runs Locust headless once per concurrency level (closed loop, 5 s warm-up excluded + MEASURE_S measured).
Client-side latency (Locust) and server-side latency (logs/requests.jsonl: handler time and model-only time) are
reported side by side, so the gap between "model latency" and "what the user sees" can be decomposed.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

import numpy as np

LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO_ROOT = os.path.abspath(os.path.join(LAB_DIR, '..'))
RESULTS = os.path.join(LAB_DIR, 'results')
LOG_DIR = os.path.join(LAB_DIR, 'logs', 'loadtest')
PY = sys.executable
LOCUST = os.path.join(os.path.dirname(PY), 'locust')
HOST, PORT = '127.0.0.1', 8765
LEVELS = [1, 10, 50, 100]
WARMUP_S = 5
MEASURE_S = int(os.environ.get('MEASURE_S', '40'))
TAG = os.environ.get('RUN_TAG', '')            # e.g. '_threads1' for the variant run
os.makedirs(RESULTS, exist_ok=True)

LAB9 = json.load(open(os.path.join(REPO_ROOT, 'lab09', 'results', 'task2_latency.json')))


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float('nan')


def power_source():
    try:
        out = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout
        return 'AC Power' if "'AC Power'" in out else ('Battery Power' if "'Battery Power'" in out else 'unknown')
    except Exception:
        return 'unknown'


def wait_health(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f'http://{HOST}:{PORT}/health', timeout=1) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            time.sleep(0.2)
    raise RuntimeError('service did not become healthy')


def server_records(t_from, t_to):
    out = []
    with open(os.path.join(LOG_DIR, 'requests.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            t = datetime.fromisoformat(r['time']).timestamp()
            if t_from <= t <= t_to:
                out.append(r)
    return out


def main():
    if os.path.exists(os.path.join(LOG_DIR, 'requests.jsonl')):
        os.remove(os.path.join(LOG_DIR, 'requests.jsonl'))
    env = dict(os.environ, LOG_DIR=LOG_DIR, TORCH_THREADS=os.environ.get('TORCH_THREADS', '4'))  # the main run used 4; '_threads1' run used 1
    server = subprocess.Popen([PY, '-m', 'uvicorn', 'app.main:app', '--host', HOST, '--port', str(PORT),
                               '--workers', '1', '--log-level', 'warning'], cwd=LAB_DIR, env=env)
    rows = []
    try:
        startup_s = wait_health()
        print(f'service healthy after {startup_s:.1f} s')
        for c in LEVELS:
            raw = os.path.join(LOG_DIR, f'raw_c{c}.json')
            t_from = time.time() + WARMUP_S
            cmd = [LOCUST, '-f', os.path.join(LAB_DIR, 'loadtest', 'locustfile.py'), '--headless',
                   '-u', str(c), '-r', str(c), '--run-time', f'{WARMUP_S + MEASURE_S}s',
                   '--host', f'http://{HOST}:{PORT}', '--only-summary', '--loglevel', 'WARNING',
                   '--stop-timeout', '5']
            print(f'--- concurrency {c} ---', flush=True)
            subprocess.run(cmd, cwd=LAB_DIR, env=dict(os.environ, RAW_OUT=raw, WARMUP_S=str(WARMUP_S)),
                           check=False, stdout=subprocess.DEVNULL,
                           stderr=open(os.path.join(LOG_DIR, f'locust_c{c}.log'), 'w'))
            t_to = time.time()
            d = json.load(open(raw))
            lat = np.array(d['latency_ms'])
            ok = np.array(d['ok'])
            srv = server_records(t_from, t_to)
            s_lat = np.array([r['latency_ms'] for r in srv])
            s_mod = np.array([r['model_ms'] for r in srv])
            row = {'concurrency': c, 'requests': int(len(lat)), 'failures': int((~ok).sum()),
                   'rps': len(lat) / d['measured_s'],
                   'p50': pct(lat, 50), 'p95': pct(lat, 95), 'p99': pct(lat, 99), 'mean': float(lat.mean()),
                   'server_handler_p50': pct(s_lat, 50), 'server_handler_p99': pct(s_lat, 99),
                   'server_model_p50': pct(s_mod, 50), 'server_model_p99': pct(s_mod, 99)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            time.sleep(2)
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=20)

    off = LAB9['pooled_1000']
    res = {'levels': rows, 'warmup_s': WARMUP_S, 'measure_s': MEASURE_S, 'startup_s': startup_s,
           'torch_threads': int(env['TORCH_THREADS']), 'power_source': power_source(),
           'load_avg_1m': os.getloadavg()[0], 'lab9_offline_b1': off}
    json.dump(res, open(os.path.join(RESULTS, f'task4_loadtest{TAG}.json'), 'w'), indent=2)

    L = [f"=== Task 4: Locust load test, uvicorn 1 worker, torch threads {res['torch_threads']}, "
         f"{WARMUP_S}s warm-up + {MEASURE_S}s measured per level, power: {res['power_source']} ===", '',
         'Client-side (Locust, end-to-end HTTP):',
         f"{'conc':>5} {'reqs':>7} {'fail':>5} {'req/s':>8} {'p50':>8} {'p95':>8} {'p99':>8}   "
         f"{'srv p50':>8} {'srv p99':>8} {'model p50':>9} {'model p99':>9}  (ms)"]
    for r in rows:
        L.append(f"{r['concurrency']:>5} {r['requests']:>7} {r['failures']:>5} {r['rps']:>8.1f} {r['p50']:>8.2f} "
                 f"{r['p95']:>8.2f} {r['p99']:>8.2f}   {r['server_handler_p50']:>8.2f} "
                 f"{r['server_handler_p99']:>8.2f} {r['server_model_p50']:>9.3f} {r['server_model_p99']:>9.3f}")
    L += ['', f"Lab 9 offline (batch 1, 8 threads, pooled 1000 calls): p50 {off['p50']:.3f}  p95 {off['p95']:.3f}  "
              f"p99 {off['p99']:.3f} ms",
          f"Online/offline p50 ratio at concurrency 1: {rows[0]['p50'] / off['p50']:.1f}x",
          f"Service start-up (process start -> /health OK): {startup_s:.1f} s"]
    text = '\n'.join(L) + '\n'
    open(os.path.join(RESULTS, f'task4_loadtest{TAG}.txt'), 'w').write(text)
    print(text)
    plot(rows, off)


def plot(rows, off):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = [r['concurrency'] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, m in (('p50', 'o'), ('p95', 's'), ('p99', '^')):
        ax[0].plot(c, [r[k] for r in rows], marker=m, label=f'online {k}')
    ax[0].plot(c, [r['server_model_p50'] for r in rows], 'k--', marker='x', label='server model-only p50')
    ax[0].axhline(off['p50'], color='grey', ls=':', label=f"Lab 9 offline p50 ({off['p50']:.2f} ms)")
    ax[0].set(xscale='log', yscale='log', xlabel='concurrent users', ylabel='latency (ms)',
              title='Latency vs concurrency')
    ax[0].set_xticks(c, [str(x) for x in c])
    ax[0].legend(fontsize=8)
    ax[1].plot(c, [r['rps'] for r in rows], marker='o')
    ax[1].set(xscale='log', xlabel='concurrent users', ylabel='requests / s', title='Throughput')
    ax[1].set_xticks(c, [str(x) for x in c])
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f'loadtest{TAG}.png'), dpi=130)


if __name__ == '__main__':
    main()
