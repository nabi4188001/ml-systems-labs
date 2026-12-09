import hashlib
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# The deployed model artifact (Task 1).
# The architecture is copied from lab07/src/common.py on purpose: the service must not import the
# training code (which pulls in torchvision and the dataset paths). The test suite checks that the
# checkpoint loads with strict=True, so a change on either side fails CI instead of failing silently.
# ==========================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.abspath(os.path.join(APP_DIR, '..'))
MODEL_DIR = os.path.join(LAB_DIR, 'model')
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(MODEL_DIR, 'baseline.pt'))
META_PATH = os.path.join(MODEL_DIR, 'model_meta.json')

CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


class BigCNN(nn.Module):
    """Lab 7 baseline (~1.04M parameters), unchanged."""
    def __init__(self, c1=32, c2=64, c3=128, c4=128, hidden=128, dropout=0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, 3, padding=1)
        self.fc1 = nn.Linear(c4 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(F.relu(self.conv4(x)), 2)
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_meta():
    with open(META_PATH) as f:
        return json.load(f)


def load_model(path=MODEL_PATH):
    m = BigCNN()
    m.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
    return m.eval()


@torch.inference_mode()
def predict_proba(model, x):
    """x: float32 tensor (N, 1, 28, 28), already normalized. Returns (N, 10) probabilities."""
    return F.softmax(model(x), dim=1)
