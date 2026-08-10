import os
import csv
import time
import joblib
import numpy as np
import pandas as pd
from typing import Optional

from .utils import ensure_dirs, get_logger

LOGGER = get_logger("detect")
LOG_FILE = "logs/anomaly_log.csv"

def detect_with_model(model_name: str = "random_forest", input_csv: Optional[str] = None):
    ensure_dirs(["logs"])
    model_path = os.path.join("models", f"{model_name}.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    pipe = joblib.load(model_path)

    if input_csv is None:
        import pandas as pd
        dpath = "data/processed/dataset_transformed.pkl"
        try:
            d = joblib.load(dpath)
        except Exception:
            d = pd.read_pickle(dpath)
        X, y = d["X_test"], d["y_test"]
        df_src = None
    else:
        df_src = pd.read_csv(input_csv, header=None)
        n_cols = df_src.shape[1]
        headers = [f"f{i}" for i in range(n_cols - 1)] + ["label"]
        df_src.columns = headers
        X = df_src.drop(columns=["label"])
        y = df_src["label"]

    preds = pipe.predict(X)

    ts = int(time.time())
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        for i, p in enumerate(preds):
            if int(p) == 1:
                w.writerow([ts, model_name, i, int(p)])
    LOGGER.info(f"Anomalies logged to {LOG_FILE}")
    return np.array(preds)

if __name__ == "__main__":
    detect_with_model("random_forest")
