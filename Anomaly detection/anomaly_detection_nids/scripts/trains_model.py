import os
import json
import joblib
import numpy as np
from typing import Dict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from .utils import ensure_dirs, get_logger

LOGGER = get_logger("train")

PROCESSED_DIR = "data/processed"
TRANSFORMED_DATA_PATH = os.path.join(PROCESSED_DIR, "dataset_transformed.pkl")
PREPROCESSOR_PATH = os.path.join(PROCESSED_DIR, "preprocessor.joblib")

MODELS_DIR = "models"
ensure_dirs([MODELS_DIR])

def _load_data():
    if not os.path.exists(TRANSFORMED_DATA_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError("Processed data or preprocessor not found. Run preprocessing first.")
    bundle = joblib.load(TRANSFORMED_DATA_PATH) if TRANSFORMED_DATA_PATH.endswith(".joblib") else None
    if bundle is None:
        bundle = joblib.load(PREPROCESSOR_PATH) if False else None  # never called
    d = None
    try:
        d = joblib.load(TRANSFORMED_DATA_PATH)
    except Exception:
        d = None
    if d is None:
        # if saved via pandas pickle:
        import pandas as pd
        d = pd.read_pickle(TRANSFORMED_DATA_PATH)
    X_train, X_test = d["X_train"], d["X_test"]
    y_train, y_test = d["y_train"], d["y_test"]
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return X_train, X_test, y_train, y_test, preprocessor

def _make_pipeline(preprocessor, estimator):
    return Pipeline(steps=[("preprocessor", preprocessor), ("clf", estimator)])

def train_knn(k: int = 5) -> str:
    X_train, X_test, y_train, y_test, preprocessor = _load_data()
    LOGGER.info(f"Training KNN (k={k})...")
    model = KNeighborsClassifier(n_neighbors=k)
    pipe = _make_pipeline(preprocessor, model)
    pipe.fit(X_train, y_train)
    out = os.path.join(MODELS_DIR, "knn.joblib")
    joblib.dump(pipe, out)
    LOGGER.info(f"Saved: {out}")
    return out

def train_svm_linear() -> str:
    X_train, X_test, y_train, y_test, preprocessor = _load_data()
    LOGGER.info("Training Linear SVM (LinearSVC)...")
    model = LinearSVC(random_state=42)
    pipe = _make_pipeline(preprocessor, model)
    pipe.fit(X_train, y_train)
    out = os.path.join(MODELS_DIR, "svm_linear.joblib")
    joblib.dump(pipe, out)
    LOGGER.info(f"Saved: {out}")
    return out

def train_random_forest(n_estimators: int = 200) -> str:
    X_train, X_test, y_train, y_test, preprocessor = _load_data()
    LOGGER.info(f"Training RandomForest (n_estimators={n_estimators})...")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    pipe = _make_pipeline(preprocessor, model)
    pipe.fit(X_train, y_train)
    out = os.path.join(MODELS_DIR, "random_forest.joblib")
    joblib.dump(pipe, out)
    LOGGER.info(f"Saved: {out}")
    return out


if __name__ == "__main__":
    # Default quick training for all three models
    ensure_dirs([PROCESSED_DIR, MODELS_DIR])
    train_knn(k=5)
    train_svm_linear()
    train_random_forest(n_estimators=200)