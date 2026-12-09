"""Unit tests for the input contract (no server, no model)."""
import numpy as np
import pytest
import torch

from app import preprocessing as pp


def test_normalize_matches_training_formula():
    raw = np.array([[0, 255], [73, 128]], dtype=np.uint8)
    expected = (raw / 255.0 - 0.2860) / 0.3530
    np.testing.assert_allclose(pp.normalize(raw), expected, atol=1e-6)
    assert pp.normalize(raw).dtype == np.float32


def test_normalize_accepts_uint8_and_unit_float_equally():
    raw = np.random.default_rng(0).integers(0, 256, (28, 28), dtype=np.uint8)
    np.testing.assert_allclose(pp.normalize(raw), pp.normalize(raw / 255.0), atol=1e-6)


def test_range_endpoints():
    assert pp.normalize(np.uint8(0)) == pytest.approx(pp.X_MIN, abs=1e-6)
    assert pp.normalize(np.uint8(255)) == pytest.approx(pp.X_MAX, abs=1e-6)


def test_denormalize_roundtrip():
    x = np.random.default_rng(1).random((28, 28)).astype(np.float32)
    np.testing.assert_allclose(pp.denormalize(pp.normalize(x)), x, atol=1e-6)


def test_validate_accepts_valid_image():
    a = pp.validate(pp.normalize(np.zeros((28, 28), np.uint8)).tolist())
    assert a.shape == (28, 28) and a.dtype == np.float32


@pytest.mark.parametrize('image, msg', [
    ([[0.0] * 28] * 27, '28 rows'),
    ([[0.0] * 28] * 27 + [[0.0] * 27], 'got 27'),
    ([[0.0] * 28] * 27 + [[0.0] * 29], 'row 27 must have 28'),
    ([[0.0] * 28] * 27 + [5.0], 'row 27 must have 28'),
    ('not an image', '28x28'),
    ([[0.0] * 28] * 27 + [[float('nan')] + [0.0] * 27], 'NaN'),
    ([[0.0] * 28] * 27 + [[float('inf')] + [0.0] * 27], 'NaN or infinite'),
    ([[255.0] * 28] * 28, 'normalized'),        # raw pixels sent without normalization
    ([[-1.0] * 28] * 28, 'normalized'),
])
def test_validate_rejects_bad_input(image, msg):
    with pytest.raises(pp.InputError, match=msg):
        pp.validate(image)


def test_validate_tolerates_float_rounding():
    pp.validate([[pp.X_MAX + 5e-4] * 28] * 28)


def test_to_tensor_shapes():
    assert pp.to_tensor(np.zeros((28, 28), np.float32)).shape == (1, 1, 28, 28)
    assert pp.to_tensor(np.zeros((5, 28, 28), np.float32)).shape == (5, 1, 28, 28)
    assert pp.to_tensor(np.zeros((28, 28))).dtype == torch.float32


def test_input_hash_is_stable_and_content_based():
    a = pp.normalize(np.zeros((28, 28), np.uint8))
    b = a.copy()
    b[0, 0] += 0.1
    assert pp.input_hash(a) == pp.input_hash(a.copy())
    assert pp.input_hash(a) != pp.input_hash(b)
    assert len(pp.input_hash(a)) == 16


def test_mean_intensity_feature():
    assert pp.mean_intensity(pp.normalize(np.zeros((28, 28), np.uint8))) == pytest.approx(0.0, abs=1e-5)
    assert pp.mean_intensity(pp.normalize(np.full((28, 28), 255, np.uint8))) == pytest.approx(1.0, abs=1e-5)
