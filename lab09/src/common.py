import os
import sys
import json
import time
import platform
import subprocess
import importlib.util
import numpy as np
import torch

# ==========================================
# Lab 9 reuses the Lab 7 model/data code and the Lab 7 baseline checkpoint + Lab 8 ONNX export.
# The protocol constants below are the ones written in lab09/protocol.md BEFORE measuring.
# ==========================================
LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO_ROOT = os.path.abspath(os.path.join(LAB_DIR, '..'))
_spec = importlib.util.spec_from_file_location('lab7', os.path.join(REPO_ROOT, 'lab07', 'src', 'common.py'))
lab7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab7)

RESULTS_DIR = os.path.join(LAB_DIR, 'results')
CKPT_DIR = os.path.join(LAB_DIR, 'checkpoints')          # not committed
BASELINE_PT = os.path.join(REPO_ROOT, 'lab07', 'checkpoints', 'baseline.pt')
BASELINE_ONNX = os.path.join(REPO_ROOT, 'lab08', 'checkpoints', 'baseline.onnx')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# ---- Protocol (protocol.md §4) ----
SEED = 42
WARMUP = 10
REPEATS = 100
BLOCKS = 10
THREADS = os.cpu_count()          # 8 on the M1
torch.set_num_threads(THREADS)

def seed_all(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)

def save_json(obj, name):
    with open(os.path.join(RESULTS_DIR, name), 'w') as f:
        json.dump(obj, f, indent=2)

def load_json(name):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)

def write_txt(lines, name):
    text = "\n".join(lines) + "\n"
    with open(os.path.join(RESULTS_DIR, name), 'w') as f:
        f.write(text)
    print(text)

def load_baseline():
    m = lab7.BigCNN()
    m.load_state_dict(torch.load(BASELINE_PT, map_location='cpu'))
    return m.eval()

def ort_session(path=BASELINE_ONNX, threads=THREADS):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])

# ==========================================
# Controlled-conditions check (protocol.md §5)
# ==========================================
def power_source():
    try:
        out = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout
        return 'AC Power' if "'AC Power'" in out else ('Battery Power' if "'Battery Power'" in out else 'unknown')
    except Exception:
        return 'unknown'

def env_snapshot():
    import onnxruntime as ort
    def sysctl(k):
        try:
            return subprocess.run(['sysctl', '-n', k], capture_output=True, text=True).stdout.strip()
        except Exception:
            return None
    snap = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'power_source': power_source(),
            'load_avg_1m': os.getloadavg()[0], 'cpu': sysctl('machdep.cpu.brand_string'),
            'logical_cpus': os.cpu_count(), 'p_cores': sysctl('hw.perflevel0.physicalcpu'),
            'e_cores': sysctl('hw.perflevel1.physicalcpu'), 'mem_gb': int(sysctl('hw.memsize') or 0) / 2**30,
            'os': platform.platform(), 'python': sys.version.split()[0], 'torch': torch.__version__,
            'onnxruntime': ort.__version__, 'numpy': np.__version__, 'torch_threads': torch.get_num_threads()}
    if snap['power_source'] != 'AC Power':
        print(f"!! WARNING: power source is {snap['power_source']} - protocol requires AC power", file=sys.stderr)
    return snap

# ==========================================
# Timing harness (protocol.md §4): returns RAW per-call times so percentiles can be computed
# ==========================================
def time_calls(fn, warmup=WARMUP, repeats=REPEATS):
    """Returns (warmup_ms, timed_ms) arrays. Warm-up calls are timed too (for cold-start analysis) but kept separate."""
    with torch.inference_mode():
        w = []
        for _ in range(warmup):
            t0 = time.perf_counter(); fn(); w.append(time.perf_counter() - t0)
        t = []
        for _ in range(repeats):
            t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return np.array(w) * 1000, np.array(t) * 1000

def stats(ms):
    ms = np.asarray(ms)
    return {'n': int(len(ms)), 'p50': float(np.percentile(ms, 50)), 'p95': float(np.percentile(ms, 95)),
            'p99': float(np.percentile(ms, 99)), 'mean': float(ms.mean()), 'std': float(ms.std(ddof=1)),
            'min': float(ms.min()), 'max': float(ms.max())}

def pt_fn(model, batch):
    x = torch.randn(batch, 1, 28, 28, generator=torch.Generator().manual_seed(SEED))
    return lambda: model(x)

def ort_fn(sess, batch):
    x = torch.randn(batch, 1, 28, 28, generator=torch.Generator().manual_seed(SEED)).numpy()
    return lambda: sess.run(None, {'input': x})
