import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .utils import ensure_dirs, get_logger

LOGGER = get_logger("preprocess")

PACKAGE_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(PACKAGE_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

DATA_PATH = os.path.join(RAW_DIR, "Raw Dataset.csv")
META_PATH = os.path.join(PROCESSED_DIR, "meta.json")
PREPROCESSOR_PATH = os.path.join(PROCESSED_DIR, "preprocessor.joblib")
TRANSFORMED_DATA_PATH = os.path.join(PROCESSED_DIR, "dataset_transformed.pkl")

def _make_headers(n_cols: int) -> List[str]:
    if n_cols < 2:
        raise ValueError("Dataset must have at least 2 columns (features + label).")
    headers = [f"f{i}" for i in range(n_cols - 1)]
    headers.append("label")
    return headers

def read_headerless_with_names(
    csv_path: str,
    sample_frac: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path, header=None, low_memory=False)
    headers = _make_headers(df_raw.shape[1])
    df_raw.columns = headers

    if df_raw["label"].dtype == object:
        try:
            df_raw["label"] = pd.to_numeric(df_raw["label"], errors="coerce").fillna(0).astype(int)
            df_raw["label"] = (df_raw["label"] != 0).astype(int)
        except Exception:
            df_raw["label"] = (df_raw["label"].astype(str).str.lower().isin(
                ["1", "true", "anomaly", "attack"]
            )).astype(int)

    df = df_raw.sample(frac=sample_frac, random_state=random_state)
    return df

def build_preprocessor(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, ColumnTransformer, List[str], List[str]]:
    X = df.drop(columns=["label"])
    y = df["label"]

    num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        n_jobs=None,
        sparse_threshold=1.0, 
    )

    return X, y, preprocessor, num_cols, cat_cols

def run_preprocessing(
    data_path: str = DATA_PATH,
    sample_frac: float = 0.002, 
    random_state: int = 42,
) -> Dict:
    ensure_dirs(["data/raw", PROCESSED_DIR, "logs"])
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    LOGGER.info("Reading dataset and assigning headers...")
    df = read_headerless_with_names(data_path, sample_frac, random_state)
    LOGGER.info(f"Sampled shape: {df.shape}")

    LOGGER.info("Building preprocessing pipeline...")
    X, y, preprocessor, num_cols, cat_cols = build_preprocessor(df)

    LOGGER.info("Train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    import joblib
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    pd.to_pickle(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        },
        TRANSFORMED_DATA_PATH,
    )

    meta = {
        "data_path": data_path,
        "sample_frac": sample_frac,
        "random_state": random_state,
        "n_features_raw": X.shape[1],
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
    }

    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=4)

    LOGGER.info(f"Saved preprocessed data to {PROCESSED_DIR}")
    return meta

if __name__ == "__main__":
    run_preprocessing()