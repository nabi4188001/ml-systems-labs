import os
import json
import time
import joblib
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import data_pipeline as dp

# ==========================================
# Individual project baseline: preprocessor + LogisticRegression in one sklearn Pipeline,
# saved to project/models/baseline.joblib, metrics written to project/metrics.json.
# ==========================================
PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, n_dup = dp.load_splits()
    model = Pipeline([('preprocess', dp.build_preprocessor()),
                      ('clf', LogisticRegression(max_iter=2000, random_state=dp.SEED))])
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    model_path = os.path.join(MODEL_DIR, 'baseline.joblib')
    joblib.dump(model, model_path)

    metrics = {
        'dataset': 'UCI Adult (OpenML adult v2)', 'task': 'binary classification, income >50K',
        'model': 'LogisticRegression(max_iter=2000) after Lab 4 preprocessing + derived features',
        'seed': dp.SEED, 'n_train': len(X_train), 'n_test': len(X_test), 'train_duplicates_dropped': n_dup,
        'positive_rate_test': float(y_test.mean()),
        'test': {'accuracy': accuracy_score(y_test, pred), 'f1': f1_score(y_test, pred),
                 'precision': precision_score(y_test, pred), 'recall': recall_score(y_test, pred),
                 'roc_auc': roc_auc_score(y_test, proba)},
        'majority_class_accuracy': float(1 - y_test.mean()),
        'train_time_s': train_time, 'model_file': 'models/baseline.joblib',
        'model_bytes': os.path.getsize(model_path),
        'data_hashes': {'X_train': dp.frame_hash(X_train), 'X_test': dp.frame_hash(X_test)},
        'sklearn': sklearn.__version__,
    }
    with open(os.path.join(PROJECT_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
