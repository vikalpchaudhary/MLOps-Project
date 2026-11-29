"""Stage 4 retraining workflow: train v2, evaluate promotion, and predict holdout."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .config import load_params
from .data import clean_data

TRAIN_PATH = Path("data/raw/train.csv")
LATER_PATH = Path("data/raw/later.csv")
HOLDOUT_PATH = Path("data/raw/holdout_features.csv")
PREDICTIONS_DIR = Path("predictions")
PREDICTIONS_PATH = PREDICTIONS_DIR / "holdout_predictions.csv"
REPORTS_FINDINGS_PATH = Path("reports/findings.yaml")
ROOT_FINDINGS_PATH = Path("findings.yaml")

NUMERIC_FEATURES = [
    "route_km",
    "stops",
    "passengers",
    "hour",
    "temp_c",
    "driver_exp_yr",
]
CATEGORICAL_FEATURES = ["weather", "depot_zone"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "delay_min"


def main():
    # 0. Fix hardcoded teammate paths in SQLite to point to the local machine
    mlruns_dir = Path("mlruns").resolve()
    mlruns_dir.mkdir(exist_ok=True)
    with sqlite3.connect("mlflow.db") as conn:
        conn.execute(
            "UPDATE experiments SET artifact_location = ? WHERE experiment_id = 1",
            ((mlruns_dir / "1").as_uri(),),
        )
        conn.execute(
            "UPDATE experiments SET artifact_location = ? WHERE experiment_id = 0",
            ((mlruns_dir / "0").as_uri(),),
        )

    params = load_params()
    name = params["registered_model_name"]
    model_path = Path(params["model_path"])

    # 1. Connect to MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(params["experiment_name"])
    client = MlflowClient()

    # 2. Load existing v1 champion model
    v1_model = joblib.load(model_path)

    # 3. Load & clean data
    train_df = clean_data(pd.read_csv(TRAIN_PATH), is_train=True)
    later_df = clean_data(pd.read_csv(LATER_PATH), is_train=False)

    # Sort later.csv by date and split 70% / 30%
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    n_total = len(later_sorted)
    n_train_later = int(0.70 * n_total)  # 210 rows

    later_train = later_sorted.iloc[:n_train_later]
    later_check = later_sorted.iloc[n_train_later:]  # 90 rows

    # 4. Evaluate v1 on check split
    v1_check_preds = v1_model.predict(later_check[FEATURES])
    mae_v1 = float(mean_absolute_error(later_check[TARGET], v1_check_preds))
    print(f"MAE v1 on check (last 30%): {mae_v1:.4f} min")

    # 5. Build combined training set for v2 (1000 train + 210 later = 1210 rows)
    v2_train_df = pd.concat([train_df, later_train], ignore_index=True)
    digest = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()

    # Clone v1 pipeline architecture and train v2
    v2_model = clone(v1_model)

    with mlflow.start_run(run_name="retrain-v2") as run:
        mlflow.log_params({
            "model_version": 2,
            "data_sha256": digest,
            "train_rows": len(v2_train_df),
            "later_split_ratio": 0.70,
        })
        v2_model.fit(v2_train_df[FEATURES], v2_train_df[TARGET])

        v2_check_preds = v2_model.predict(later_check[FEATURES])
        mae_v2 = float(mean_absolute_error(later_check[TARGET], v2_check_preds))
        mlflow.log_metric("mae_check", mae_v2)
        print(f"MAE v2 on check (last 30%): {mae_v2:.4f} min")

        # Log scikit-learn model artifact
        sample = v2_train_df[FEATURES].iloc[:10]
        model_info = mlflow.sklearn.log_model(
            v2_model,
            "model",
            input_example=sample,
            serialization_format="cloudpickle",
        )

    # Register v2 in MLflow Model Registry
    v2_reg = mlflow.register_model(model_info.model_uri, name)
    v2_version = int(v2_reg.version)
    print(f"Registered {name} version {v2_version}")

    # 6. Promotion decision (must improve by at least 8%)
    improvement = (mae_v1 - mae_v2) / mae_v1
    print(f"Improvement: {improvement * 100:.2f}% (Threshold: 8.0%)")

    if improvement >= 0.08:
        decision = "promote"
        champion_version = v2_version
        champion_model = v2_model
        print(f"PROMOTING v2 (version {v2_version}) to @champion!")
    else:
        decision = "keep"
        champion_version = 1
        champion_model = v1_model
        print("KEEPING v1 as @champion.")

    # Set champion alias in MLflow
    client.set_registered_model_alias(name, "champion", champion_version)

    # Save champion model to models/model.joblib
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(champion_model, model_path)
    print(f"Saved @champion (version {champion_version}) to {model_path}")

    # 7. Predict Holdout Features
    holdout_df = pd.read_csv(HOLDOUT_PATH)
    holdout_preds = champion_model.predict(holdout_df[FEATURES])

    PREDICTIONS_DIR.mkdir(exist_ok=True)
    pred_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": holdout_preds,
    })
    pred_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Saved {len(pred_df)} holdout predictions to {PREDICTIONS_PATH}")

    # 8. Update findings.yaml in both locations
    for findings_file in [REPORTS_FINDINGS_PATH, ROOT_FINDINGS_PATH]:
        with open(findings_file, "r") as f:
            data = yaml.safe_load(f)

        data["tracking"]["champion_version"] = champion_version
        data["monitoring"]["mae_v1_on_check"] = mae_v1
        data["monitoring"]["mae_v2_on_check"] = mae_v2
        data["monitoring"]["decision"] = decision

        with open(findings_file, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        print(f"Updated {findings_file}")


if __name__ == "__main__":
    main()