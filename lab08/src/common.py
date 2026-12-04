import os
import importlib.util
import json
import torch
import platform

# ==========================================
# Lab 8 reuses the data loader, models, training/eval helpers and latency code from Lab 7,
# and loads the Lab 7 checkpoints (baseline, structured-pruned, distilled student).
# ==========================================
LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO_ROOT = os.path.abspath(os.path.join(LAB_DIR, '..'))
# Lab 7's module is also called common.py, so it is loaded under the name `lab7`.
_spec = importlib.util.spec_from_file_location('lab7', os.path.join(REPO_ROOT, 'lab07', 'src', 'common.py'))
lab7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab7)

RESULTS_DIR = os.path.join(LAB_DIR, 'results')
CKPT_DIR = os.path.join(LAB_DIR, 'checkpoints')     # ONNX file, not committed
LAB7_CKPT = lab7.CKPT_DIR
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# Quantization backend: fbgemm on x86 (Intel/AMD), qnnpack on ARM (Apple Silicon).
BACKEND = 'qnnpack' if platform.machine() in ('arm64', 'aarch64') else 'fbgemm'
torch.backends.quantized.engine = BACKEND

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

# ==========================================
# Lab 7 models
# ==========================================
def load_baseline():
    m = lab7.BigCNN()
    m.load_state_dict(torch.load(os.path.join(LAB7_CKPT, 'baseline.pt'), map_location='cpu'))
    return m.eval()

def load_pruned():
    """Structured 50% filters: the only Lab 7 pruned model that was actually faster on the CPU."""
    ck = torch.load(os.path.join(LAB7_CKPT, 'structured_0.5.pt'), map_location='cpu')
    m = lab7.BigCNN(*ck['channels'])
    m.load_state_dict(ck['state_dict'])
    return m.eval()

def load_distilled():
    m = lab7.SmallCNN()
    m.load_state_dict(torch.load(os.path.join(LAB7_CKPT, 'student_distilled.pt'), map_location='cpu'))
    return m.eval()

# ==========================================
# Evaluation, size, latency (all on the CPU, since quantized kernels are CPU-only)
# ==========================================
def evaluate_cpu(model, data):
    acc, _ = lab7.evaluate(model, *data['test'], device=torch.device('cpu'))
    return acc

def size_bytes(model):
    return lab7.serialized_size_bytes(model.state_dict())

def latencies(model):
    torch.set_num_threads(os.cpu_count())
    b1 = lab7.model_latency(model, batch_size=1, repeats=500)
    b1_t1 = lab7.model_latency(model, batch_size=1, threads=1, repeats=300)
    b256 = lab7.model_latency(model, batch_size=256, warmup=5, repeats=40)
    return {'b1_ms': b1[0], 'b1_1thread_ms': b1_t1[0], 'b256_ms': b256[0]}
