"""API tests through FastAPI's TestClient (in-process, no network)."""
import json

import numpy as np
import pytest

from app.model import CLASSES


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok' and body['model_loaded'] is True
    assert body['model_version'].startswith('fashion-bigcnn-baseline@')


def test_predict_valid_image(client, sample_image):
    image, label = sample_image
    r = client.post('/predict', json={'image': image})
    assert r.status_code == 200
    body = r.json()
    assert len(body['probabilities']) == 10
    assert sum(body['probabilities']) == pytest.approx(1.0, abs=1e-4)
    assert all(0.0 <= p <= 1.0 for p in body['probabilities'])
    assert body['prediction'] == int(np.argmax(body['probabilities']))
    assert body['label'] == CLASSES[body['prediction']]
    assert body['prediction'] == label                    # this image is classified correctly
    assert body['latency_ms'] > 0


def test_predict_is_deterministic(client, sample_image):
    a = client.post('/predict', json={'image': sample_image[0]}).json()
    b = client.post('/predict', json={'image': sample_image[0]}).json()
    assert a['probabilities'] == b['probabilities']       # model.eval(): dropout off


@pytest.mark.parametrize('payload, fragment', [
    ({'image': [[0.0] * 28] * 27}, '28 rows'),
    ({'image': [[0.0] * 28] * 27 + [[0.0] * 10]}, 'row 27'),
    ({'image': [[255.0] * 28] * 28}, 'normalized'),
    ({'image': [['a'] * 28] * 28}, 'image'),
    ({'img': [[0.0] * 28] * 28}, 'image'),
    ({}, 'image'),
])
def test_predict_bad_input_returns_clear_400(client, payload, fragment):
    r = client.post('/predict', json=payload)
    assert r.status_code == 400
    body = r.json()
    assert body['error'] == 'invalid_input'
    assert fragment in body['detail']


def test_predict_malformed_json_returns_400(client):
    r = client.post('/predict', content=b'{"image": [[0.0,', headers={'content-type': 'application/json'})
    assert r.status_code == 400


def test_every_request_is_logged(client, log_dir, sample_image):
    path = log_dir / 'requests.jsonl'
    before = len(path.read_text().splitlines()) if path.exists() else 0
    client.post('/predict', json={'image': sample_image[0]})
    client.post('/predict', json={'image': [[0.0] * 28] * 3})          # rejected -> not a prediction, not logged
    lines = path.read_text().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    for key in ('time', 'input_hash', 'prediction', 'confidence', 'latency_ms'):
        assert key in rec


def test_drift_endpoint(client):
    r = client.get('/drift')
    assert r.status_code == 200
