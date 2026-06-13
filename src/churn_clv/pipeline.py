import json
from datetime import datetime, timezone

import pandas as pd

from churn_clv.config import (
    ARTIFACT_PATH,
    ARTIFACT_VERSION,
    CHURN_TARGET,
    CLV_TARGET,
    METRICS_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    ensure_dirs,
)
from churn_clv.data import prepare_datasets
from churn_clv.features import FeaturePreprocessor
from churn_clv.metrics import best_f1_threshold, classification_metrics, regression_metrics
from churn_clv.models import LogisticRegressionGD, RidgeRegressor
from churn_clv.validation import validate_training_data


def train_pipeline(force_data=False):
    ensure_dirs()
    train_df, test_df = prepare_datasets(force=force_data)
    validate_training_data(train_df)
    validate_training_data(test_df)

    preprocessor = FeaturePreprocessor()
    X_train = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)

    y_churn_train = train_df[CHURN_TARGET].to_numpy()
    y_churn_test = test_df[CHURN_TARGET].to_numpy()
    y_clv_train = train_df[CLV_TARGET].to_numpy()
    y_clv_test = test_df[CLV_TARGET].to_numpy()

    churn_model = LogisticRegressionGD().fit(X_train, y_churn_train)
    clv_model = RidgeRegressor(alpha=4.0).fit(X_train, y_clv_train)

    train_churn_prob = churn_model.predict_proba(X_train)
    selected_threshold = best_f1_threshold(y_churn_train, train_churn_prob)
    churn_prob = churn_model.predict_proba(X_test)
    clv_pred = clv_model.predict(X_test)

    metrics = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "classification": classification_metrics(y_churn_test, churn_prob, threshold=selected_threshold),
        "regression": regression_metrics(y_clv_test, clv_pred),
        "artifact_path": str(ARTIFACT_PATH),
        "train_data_path": str(TRAIN_DATA_PATH),
        "test_data_path": str(TEST_DATA_PATH),
    }

    artifacts = {
        "artifact_version": ARTIFACT_VERSION,
        "created_at_utc": metrics["created_at_utc"],
        "decision_threshold": selected_threshold,
        "training_summary": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "feature_count": int(X_train.shape[1]),
        },
        "preprocessor": preprocessor.to_dict(),
        "churn_model": churn_model.to_dict(),
        "clv_model": clv_model.to_dict(),
    }

    ARTIFACT_PATH.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    scored = test_df[["customer_id", "monthly_spend", CHURN_TARGET, CLV_TARGET]].copy()
    scored["predicted_churn_probability"] = churn_prob.round(4)
    scored["predicted_12m_revenue"] = clv_pred.round(2)
    scored.to_csv(TEST_DATA_PATH.with_name("test_scored.csv"), index=False)

    return metrics


def print_metrics(metrics):
    print(json.dumps(metrics, indent=2))


def load_customer_json(path):
    with open(path, encoding="utf-8-sig") as input_file:
        return pd.DataFrame([json.load(input_file)])
