import hashlib
import math

import numpy as np
import torch

# ==========================================
# Input contract (Task 1)
#   input : one 28x28 grayscale image, float32, NORMALIZED exactly like training:
#           x = (pixel / 255 - MEAN) / STD   (Fashion-MNIST mean/std, same as Labs 3-9)
#   output: 10 class probabilities (softmax), summing to 1
# Clients holding raw pixels use `normalize()`; the service only accepts normalized values,
# so a client that forgets to normalize is rejected (values > 2.02 are impossible after normalization).
# ==========================================
MEAN, STD = 0.2860, 0.3530
H = W = 28
X_MIN = (0.0 - MEAN) / STD          # -0.8102  (black pixel)
X_MAX = (1.0 - MEAN) / STD          #  2.0227  (white pixel)
TOL = 1e-3                          # float rounding on the client side


class InputError(ValueError):
    """Raised for any input that breaks the contract. The API maps it to HTTP 400."""


def normalize(pixels):
    """Raw pixels (uint8 0..255, or float 0..1) -> normalized float32 array (..., 28, 28)."""
    a = np.asarray(pixels)
    a = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)
    return ((a - MEAN) / STD).astype(np.float32)


def denormalize(x):
    """Normalized -> pixel intensity in [0, 1]."""
    return np.asarray(x, dtype=np.float32) * STD + MEAN


def validate(image):
    """Checks shape, finiteness and range of ONE image. Returns a (28, 28) float32 array or raises InputError."""
    if not isinstance(image, (list, tuple, np.ndarray)):
        raise InputError("'image' must be a 28x28 array of numbers")
    if len(image) != H:
        raise InputError(f"'image' must have {H} rows, got {len(image)}")
    for i, row in enumerate(image):
        if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != W:
            got = len(row) if isinstance(row, (list, tuple, np.ndarray)) else type(row).__name__
            raise InputError(f"row {i} must have {W} values, got {got}")
    try:
        a = np.asarray(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError("'image' must contain only numbers")
    if not np.isfinite(a).all():
        raise InputError("'image' contains NaN or infinite values")
    lo, hi = float(a.min()), float(a.max())
    if lo < X_MIN - TOL or hi > X_MAX + TOL:
        raise InputError(
            f"values must be normalized to [{X_MIN:.4f}, {X_MAX:.4f}] "
            f"(x = (pixel/255 - {MEAN}) / {STD}); got min={lo:.4f}, max={hi:.4f}")
    return a


def to_tensor(a):
    """(28, 28) or (N, 28, 28) float32 array -> (N, 1, 28, 28) tensor."""
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    if t.dim() == 2:
        t = t.unsqueeze(0)
    return t.unsqueeze(1)


def input_hash(a):
    """Short content hash of the validated float32 input (lets us find duplicates without logging the image)."""
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()[:16]


def mean_intensity(a):
    """Drift feature: mean pixel intensity in [0, 1] of one normalized image."""
    v = float(denormalize(a).mean())
    return v if math.isfinite(v) else 0.0
