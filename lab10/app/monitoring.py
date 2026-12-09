import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
from scipy.stats import ks_2samp

# ==========================================
# Task 6: request logging, drift detection, alerting, retraining policy
# ==========================================
log = logging.getLogger('lab10.monitoring')

KS_P_ALERT = 0.01        # alert if KS p-value < 0.01 ...
PSI_ALERT = 0.2          # ... or PSI > 0.2
WINDOW = 200             # recent requests compared against the training reference
CHECK_EVERY = 50         # run the test every 50 requests once the window is full
# One incident should page once, not hundreds of times: the first load test (Task 4) produced 202 alerts in
# ~15 minutes of CLEAN traffic. Checks still run and are visible at /drift; only the alert is rate-limited.
ALERT_COOLDOWN_S = float(os.environ.get('ALERT_COOLDOWN_S', '300'))
RETRAIN_DRIFT_DAYS = 3   # retrain if drift alert on 3 consecutive days ...
RETRAIN_ACC_DROP = 0.05  # ... or labelled accuracy falls more than 5 points below the reference


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


class JsonlWriter:
    """Thread-safe append-only JSON-lines file (the endpoint runs in a thread pool)."""
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record):
        line = json.dumps(record, separators=(',', ':')) + '\n'
        with self._lock, open(self.path, 'a') as f:
            f.write(line)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------- drift statistics ----------
def psi(reference, current, bins=10, eps=1e-4):
    """Population Stability Index with bins at the reference deciles. <0.1 stable, 0.1-0.2 moderate, >0.2 shift."""
    reference, current = np.asarray(reference), np.asarray(current)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_test(reference, current):
    ks = ks_2samp(reference, current)
    p = psi(reference, current)
    return {'n_current': int(len(current)), 'ks_stat': float(ks.statistic), 'ks_p': float(ks.pvalue),
            'psi': p, 'current_mean': float(np.mean(current)), 'reference_mean': float(np.mean(reference)),
            'alert': bool(ks.pvalue < KS_P_ALERT or p > PSI_ALERT)}


class Monitor:
    """Logs every request and runs a sliding-window drift test on the mean pixel intensity of each input."""
    def __init__(self, log_dir, reference, window=WINDOW, check_every=CHECK_EVERY):
        self.requests = JsonlWriter(os.path.join(log_dir, 'requests.jsonl'))
        self.alerts = JsonlWriter(os.path.join(log_dir, 'alerts.jsonl'))
        self.reference = np.asarray(reference, dtype=np.float64)
        self.window = deque(maxlen=window)
        self.check_every = check_every
        self.n_seen = 0
        self.last_report = None
        self.last_alert_t = -float('inf')
        self.suppressed = 0
        self._lock = threading.Lock()

    def log_request(self, h, pred, conf, latency_ms, model_ms, feature):
        self.requests.write({'time': utc_now(), 'input_hash': h, 'prediction': int(pred),
                             'confidence': round(float(conf), 5), 'latency_ms': round(latency_ms, 3),
                             'model_ms': round(model_ms, 3), 'mean_intensity': round(feature, 5)})
        with self._lock:
            self.window.append(feature)
            self.n_seen += 1
            due = len(self.window) == self.window.maxlen and self.n_seen % self.check_every == 0
            current = np.array(self.window) if due else None
        if due:
            self.check(current)

    def check(self, current=None):
        if current is None:
            with self._lock:
                current = np.array(self.window)
        if len(current) < 20:
            return {'status': 'not enough data', 'n_current': int(len(current))}
        rep = {'time': utc_now(), 'feature': 'mean_intensity', 'window': int(len(current)),
               **drift_test(self.reference, current)}
        self.last_report = rep
        if rep['alert']:
            with self._lock:
                now = time.monotonic()
                if now - self.last_alert_t < ALERT_COOLDOWN_S:
                    self.suppressed += 1
                    return rep
                self.last_alert_t, suppressed, self.suppressed = now, self.suppressed, 0
            self.alerts.write({'level': 'ALERT', 'type': 'input_drift', 'suppressed_since_last': suppressed, **rep})
            log.warning("DRIFT ALERT: KS p=%.2e (thr %.2f), PSI=%.3f (thr %.1f), mean intensity %.3f vs ref %.3f",
                        rep['ks_p'], KS_P_ALERT, rep['psi'], PSI_ALERT, rep['current_mean'], rep['reference_mean'])
        return rep


# ---------- retraining policy (batch job over the logs, e.g. run once a day) ----------
def daily_drift(reference, entries):
    """One drift test over all requests of one day."""
    return drift_test(reference, [e['mean_intensity'] for e in entries])


def retraining_decision(daily_alerts, reference_acc=None, current_acc=None):
    """
    Policy: retrain when (a) the daily drift alert fired on the last 3 consecutive days, or
    (b) accuracy on freshly labelled traffic is more than 5 points below the reference (Lab 8) accuracy.
    A single alert day is NOT enough: one odd day (a holiday, a batch of unusual products) should be looked at,
    not trigger an expensive retrain.
    """
    reasons = []
    streak = 0
    for a in reversed(daily_alerts):
        if not a:
            break
        streak += 1
    if streak >= RETRAIN_DRIFT_DAYS:
        reasons.append(f'drift alert on {streak} consecutive days (>= {RETRAIN_DRIFT_DAYS})')
    if reference_acc is not None and current_acc is not None and reference_acc - current_acc > RETRAIN_ACC_DROP:
        reasons.append(f'accuracy {current_acc:.4f} is {100 * (reference_acc - current_acc):.1f} points '
                       f'below reference {reference_acc:.4f} (> {100 * RETRAIN_ACC_DROP:.0f})')
    return {'retrain': bool(reasons), 'drift_streak_days': streak, 'reasons': reasons}
