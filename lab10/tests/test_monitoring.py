"""Drift statistics, alerting and the retraining policy."""
import json

import numpy as np

from app import monitoring as mon


def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.29, 0.12, 5000)
    assert mon.psi(ref, ref) < 1e-6
    assert mon.psi(ref, rng.normal(0.29, 0.12, 2000)) < 0.1
    assert mon.psi(ref, rng.normal(0.50, 0.12, 2000)) > mon.PSI_ALERT


def test_drift_test_alert_rule():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.29, 0.12, 5000)
    assert not mon.drift_test(ref, rng.normal(0.29, 0.12, 200))['alert']
    shifted = mon.drift_test(ref, rng.normal(0.45, 0.12, 200))
    assert shifted['alert'] and shifted['ks_p'] < mon.KS_P_ALERT


def test_monitor_writes_alert(tmp_path):
    rng = np.random.default_rng(2)
    m = mon.Monitor(str(tmp_path), rng.normal(0.29, 0.12, 5000), window=100, check_every=50)
    for v in rng.normal(0.55, 0.12, 200):
        m.log_request('h', 0, 0.9, 1.0, 0.5, float(v))
    alerts = [json.loads(l) for l in (tmp_path / 'alerts.jsonl').read_text().splitlines()]
    assert len(alerts) == 1 and alerts[0]['type'] == 'input_drift'   # 3 failing checks, 2 suppressed by cooldown
    assert m.suppressed == 2 and m.last_report['alert']
    assert len((tmp_path / 'requests.jsonl').read_text().splitlines()) == 200


def test_retraining_policy():
    assert not mon.retraining_decision([True, True])['retrain']
    assert not mon.retraining_decision([True, True, False])['retrain']
    assert not mon.retraining_decision([True, False, True, True])['retrain']
    assert mon.retraining_decision([False, True, True, True])['retrain']
    assert mon.retraining_decision([False], reference_acc=0.9263, current_acc=0.87)['retrain']
    assert not mon.retraining_decision([False], reference_acc=0.9263, current_acc=0.89)['retrain']
