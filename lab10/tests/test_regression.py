"""Regression tests: the artifact must not get worse than Lab 8 accuracy - 0.02 on the fixed 1000 images."""
import json
import os

import numpy as np
import torch

from app import preprocessing as pp
from app.model import MODEL_PATH, META_PATH, file_sha256, load_model, predict_proba

LAB8_ACC = 0.99   # DELIBERATE FAILURE for the CI demo (real value: 0.9263)
THRESHOLD = LAB8_ACC - 0.02            # 0.9063


def test_threshold_matches_meta():
    meta = json.load(open(META_PATH))
    assert abs(meta['regression_set']['threshold'] - THRESHOLD) < 1e-9


def test_artifact_hash_matches_meta():
    assert file_sha256(MODEL_PATH) == json.load(open(META_PATH))['sha256']


def test_regression_accuracy_on_fixed_1000(regression_set):
    images, labels = regression_set
    assert images.shape == (1000, 28, 28) and images.dtype == np.uint8
    model = load_model()
    probs = predict_proba(model, pp.to_tensor(pp.normalize(images)))
    acc = float((probs.argmax(1).numpy() == labels).mean())
    print(f'regression accuracy = {acc:.4f} (threshold {THRESHOLD:.4f})')
    assert acc >= THRESHOLD, f'accuracy {acc:.4f} < threshold {THRESHOLD:.4f}'


def test_api_path_agrees_with_direct_path(client, regression_set):
    """The served path (JSON -> validate -> tensor) must give the same answer as the offline path."""
    images, _ = regression_set
    model = load_model()
    direct = predict_proba(model, pp.to_tensor(pp.normalize(images[:20]))).argmax(1).tolist()
    served = [client.post('/predict', json={'image': pp.normalize(img).tolist()}).json()['prediction']
              for img in images[:20]]
    assert served == direct
