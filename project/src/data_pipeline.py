import os
import hashlib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

# ==========================================
# Individual project data pipeline (Lab 4 approach): UCI Adult income, binary target >50K.
#   1. ingest from OpenML into <repo>/data
#   2. stratified 70/30 split BEFORE any cleaning (no leakage)
#   3. drop exact duplicates from train only
#   4. derived features capital_net, hours_per_age
#   5. preprocessor (median/mode imputation, 1st/99th clipping, scaling, one-hot) fit on train only
# ==========================================
SEED = 42
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.path.join(REPO_ROOT, 'data')

NUMERIC = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week',
           'capital_net', 'hours_per_age']
CATEGORICAL = ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex',
               'native-country']

class ClipOutliers(BaseEstimator, TransformerMixin):
    """Clips numeric features to the 1st and 99th percentiles fitted on the training data."""
    def fit(self, X, y=None):
        self.lower_ = np.percentile(X, 1, axis=0)
        self.upper_ = np.percentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)

def add_features(X):
    X = X.copy()
    X['capital_net'] = X['capital-gain'] - X['capital-loss']
    X['hours_per_age'] = X['hours-per-week'] / (X['age'] - 16)
    return X

def build_preprocessor():
    numeric = Pipeline([('imputer', SimpleImputer(strategy='median')), ('clipper', ClipOutliers()),
                        ('scaler', StandardScaler())])
    categorical = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                            ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num', numeric, NUMERIC), ('cat', categorical, CATEGORICAL)])

def load_splits():
    adult = fetch_openml(name='adult', version=2, as_frame=True, data_home=DATA_DIR, parser='auto')
    X, y = adult.data, (adult.target == '>50K').astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    dup = pd.concat([X_train, y_train], axis=1).duplicated()
    X_train, y_train = X_train[~dup].reset_index(drop=True), y_train[~dup].reset_index(drop=True)
    return add_features(X_train), add_features(X_test), y_train, y_test.reset_index(drop=True), int(dup.sum())

def frame_hash(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
