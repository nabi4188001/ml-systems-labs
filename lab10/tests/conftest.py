import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, LAB_DIR)


@pytest.fixture(scope='session')
def log_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('logs')
    os.environ['LOG_DIR'] = str(d)          # must be set before app.main is imported
    return d


@pytest.fixture(scope='session')
def client(log_dir):
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:              # `with` runs the lifespan -> model loaded once
        yield c


@pytest.fixture(scope='session')
def regression_set():
    d = np.load(os.path.join(LAB_DIR, 'data', 'regression_1000.npz'))
    return d['images'], d['labels']


@pytest.fixture(scope='session')
def sample_image(regression_set):
    from app import preprocessing as pp
    return pp.normalize(regression_set[0][0]).tolist(), int(regression_set[1][0])
