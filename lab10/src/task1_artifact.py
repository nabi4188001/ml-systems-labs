"""
Task 1: select and freeze the final model artifact.

- copies the Lab 7 baseline checkpoint (the model benchmarked in Lab 9) into lab10/model/
- re-checks its test accuracy against the Lab 8 number and writes model_meta.json (schema, hash, thresholds)
- freezes the fixed 1000-image regression set (seed 42) as raw uint8 -> data/regression_1000.npz
- builds the drift reference (mean pixel intensity of 5000 training images) -> data/drift_reference.npz
Only this script needs the full dataset and lab07 code; the service and CI use the frozen files.
"""
import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import torch

LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO_ROOT = os.path.abspath(os.path.join(LAB_DIR, '..'))
sys.path.insert(0, LAB_DIR)
from app import preprocessing as pp                                   # noqa: E402
from app.model import BigCNN, CLASSES, MODEL_DIR, file_sha256, predict_proba  # noqa: E402

_spec = importlib.util.spec_from_file_location('lab7', os.path.join(REPO_ROOT, 'lab07', 'src', 'common.py'))
lab7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab7)
from torchvision import datasets                                       # noqa: E402

LAB8_ACC = 0.9263            # Lab 8 report, baseline BigCNN fp32, 10k test images
THRESHOLD = round(LAB8_ACC - 0.02, 4)
SEED = 42
DATA_OUT = os.path.join(LAB_DIR, 'data')
RESULTS = os.path.join(LAB_DIR, 'results')
os.makedirs(DATA_OUT, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)


def main():
    assert abs(pp.MEAN - lab7.MEAN) < 1e-9 and abs(pp.STD - lab7.STD) < 1e-9, 'normalization differs from training'
    src = os.path.join(REPO_ROOT, 'lab07', 'checkpoints', 'baseline.pt')
    dst = os.path.join(MODEL_DIR, 'baseline.pt')
    os.makedirs(MODEL_DIR, exist_ok=True)
    shutil.copyfile(src, dst)

    model = BigCNN()
    model.load_state_dict(torch.load(dst, map_location='cpu'), strict=True)
    model.eval()

    test = datasets.FashionMNIST(root=lab7.DATA_DIR, train=False, download=False)
    train = datasets.FashionMNIST(root=lab7.DATA_DIR, train=True, download=False)
    x_test_u8, y_test = test.data.numpy(), test.targets.numpy()

    # full-test-set accuracy through the SERVICE preprocessing path
    probs = torch.cat([predict_proba(model, pp.to_tensor(pp.normalize(x_test_u8[i:i + 1000])))
                       for i in range(0, len(x_test_u8), 1000)])
    acc_full = float((probs.argmax(1).numpy() == y_test).mean())

    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(x_test_u8), 1000, replace=False))
    reg_x, reg_y = x_test_u8[idx], y_test[idx]
    reg_probs = predict_proba(model, pp.to_tensor(pp.normalize(reg_x)))
    acc_1000 = float((reg_probs.argmax(1).numpy() == reg_y).mean())
    np.savez_compressed(os.path.join(DATA_OUT, 'regression_1000.npz'), images=reg_x, labels=reg_y, indices=idx)

    # drift reference: training split only (same 55k/5k split as Lab 7, the validation 5k are excluded)
    perm = torch.randperm(len(train.data), generator=torch.Generator().manual_seed(42)).numpy()
    train_idx = perm[5000:]
    ref_idx = rng.choice(train_idx, 5000, replace=False)
    ref = train.data.numpy()[ref_idx].astype(np.float32).reshape(5000, -1).mean(1) / 255.0
    np.savez_compressed(os.path.join(DATA_OUT, 'drift_reference.npz'), mean_intensity=ref.astype(np.float32),
                        train_indices=ref_idx)

    meta = {
        'name': 'fashion-bigcnn-baseline', 'source': 'lab07/checkpoints/baseline.pt', 'sha256': file_sha256(dst),
        'framework': f'torch {torch.__version__}', 'params': sum(p.numel() for p in model.parameters()),
        'input_schema': {'shape': [28, 28], 'dtype': 'float32', 'layout': 'grayscale, row-major',
                         'normalization': f'(pixel/255 - {pp.MEAN}) / {pp.STD}',
                         'valid_range': [round(pp.X_MIN, 4), round(pp.X_MAX, 4)]},
        'output_schema': {'probabilities': '10 floats, softmax, sum to 1', 'classes': CLASSES},
        'lab8_test_accuracy': LAB8_ACC, 'recheck_test_accuracy_10k': acc_full,
        'regression_set': {'n': 1000, 'seed': SEED, 'accuracy': acc_1000, 'threshold': THRESHOLD},
        'drift_reference': {'feature': 'mean pixel intensity [0,1]', 'n': 5000, 'mean': float(ref.mean()),
                            'std': float(ref.std())},
    }
    with open(os.path.join(MODEL_DIR, 'model_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    lines = [
        '=== Task 1: final model artifact ===', '',
        f"artifact        : lab10/model/baseline.pt (copied from {meta['source']})",
        f"sha256          : {meta['sha256']}",
        f"parameters      : {meta['params']:,}",
        f"input schema    : 28x28 float32, normalized (pixel/255 - {pp.MEAN})/{pp.STD}, "
        f"range [{pp.X_MIN:.4f}, {pp.X_MAX:.4f}]",
        f"output schema   : 10 softmax probabilities ({', '.join(CLASSES)})",
        f"Lab 8 accuracy  : {LAB8_ACC:.4f}",
        f"re-check, 10k   : {acc_full:.4f} (service preprocessing path)",
        f"regression set  : 1000 test images, seed {SEED}, accuracy {acc_1000:.4f}",
        f"CI threshold    : Lab 8 acc - 0.02 = {THRESHOLD:.4f}  (margin {acc_1000 - THRESHOLD:+.4f})",
        f"drift reference : 5000 train images, mean intensity {ref.mean():.4f} +- {ref.std():.4f}",
    ]
    text = '\n'.join(lines) + '\n'
    open(os.path.join(RESULTS, 'task1_artifact.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
