import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from .utils import ensure_dirs, get_logger

LOGGER = get_logger("evaluate")

PROCESSED_DIR = "data/processed"
TRANSFORMED_DATA_PATH = os.path.join(PROCESSED_DIR, "dataset_transformed.pkl")

MODELS_DIR = "models"
METRICS_DIR = os.path.join(MODELS_DIR, "metrics")
PLOTS_DIR = os.path.join(MODELS_DIR, "plots")
ensure_dirs([MODELS_DIR, METRICS_DIR, PLOTS_DIR])

def _load_test_data():
    import pandas as pd
    d = None
    try:
        d = joblib.load(TRANSFORMED_DATA_PATH)
    except Exception:
        d = None
    if d is None:
        d = pd.read_pickle(TRANSFORMED_DATA_PATH)
    return d["X_test"], d["y_test"] 

def evaluate_one(model_name: str, model_path: str) -> dict:
    X_test, y_test = _load_test_data()
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    pipe = joblib.load(model_path) 

    LOGGER.info(f"Evaluating {model_name}...")
    y_pred = pipe.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Save metrics
    metrics_path = os.path.join(METRICS_DIR, f"{model_name}.json")
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=4)

    # Save plot
    fig, ax = plt.subplots(figsize=(5,5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, colorbar=False)
    plot_path = os.path.join(PLOTS_DIR, f"{model_name}_cm.png")
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "model": model_name,
        "accuracy": report.get("accuracy", None),
        "metrics_path": metrics_path,
        "plot_path": plot_path,
        "report": report
    }

def evaluate_all() -> dict:
    models = {
        "knn": os.path.join(MODELS_DIR, "knn.joblib"),
        "svm_linear": os.path.join(MODELS_DIR, "svm_linear.joblib"),
        "random_forest": os.path.join(MODELS_DIR, "random_forest.joblib"),
    }
    results = {}
    for name, path in models.items():
        if os.path.exists(path):
            results[name] = evaluate_one(name, path)
        else:
            LOGGER.warning(f"Skipping {name}, not found at {path}")
    # Also dump a combined metrics file
    with open(os.path.join(METRICS_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=4)
    return results

if __name__ == "__main__":
    ensure_dirs([PROCESSED_DIR, MODELS_DIR, METRICS_DIR, PLOTS_DIR])
    evaluate_all()