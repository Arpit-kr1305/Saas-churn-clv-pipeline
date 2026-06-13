import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from churn_clv.config import ARTIFACT_PATH, ARTIFACT_VERSION
from churn_clv.features import FeaturePreprocessor
from churn_clv.models import LogisticRegressionGD, RidgeRegressor
from churn_clv.validation import validate_customer_payload


@lru_cache(maxsize=4)
def load_artifacts(path=ARTIFACT_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Model artifacts not found. Run: python src/run_pipeline.py train")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"preprocessor", "churn_model", "clv_model"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Model artifact is missing sections: {', '.join(missing)}.")

    version = int(payload.get("artifact_version", 0))
    if version not in {0, ARTIFACT_VERSION}:
        raise ValueError(
            f"Unsupported artifact version {version}; expected {ARTIFACT_VERSION}. Retrain the models."
        )

    artifacts = {
        "preprocessor": FeaturePreprocessor.from_dict(payload["preprocessor"]),
        "churn_model": LogisticRegressionGD.from_dict(payload["churn_model"]),
        "clv_model": RidgeRegressor.from_dict(payload["clv_model"]),
        "decision_threshold": float(payload.get("decision_threshold", 0.5)),
        "created_at_utc": payload.get("created_at_utc"),
    }
    feature_count = len(artifacts["preprocessor"].feature_names)
    if len(artifacts["churn_model"].weights or []) != feature_count:
        raise ValueError("Churn model feature count does not match the preprocessor.")
    if len(artifacts["clv_model"].weights or []) != feature_count:
        raise ValueError("CLV model feature count does not match the preprocessor.")
    if not 0 < artifacts["decision_threshold"] < 1:
        raise ValueError("Artifact decision_threshold must be between 0 and 1.")
    return artifacts


def risk_bucket(churn_probability, decision_threshold=0.5):
    if churn_probability >= 0.7:
        return "high"
    if churn_probability >= decision_threshold:
        return "medium"
    return "low"


def recommended_action(bucket, revenue_at_risk):
    if bucket == "high" and revenue_at_risk >= 5000:
        return "Executive outreach plus retention offer"
    if bucket == "high":
        return "Customer success intervention within 24 hours"
    if bucket == "medium":
        return "Trigger adoption playbook and product-usage review"
    return "Monitor account health and continue lifecycle nurture"


def _format_prediction(customer, churn_probability, estimated_12m_revenue, decision_threshold):
    revenue_at_risk = float(churn_probability * estimated_12m_revenue)
    bucket = risk_bucket(churn_probability, decision_threshold)
    return {
        "customer_id": customer["customer_id"],
        "churn_probability": round(float(churn_probability), 4),
        "churn_prediction": bool(churn_probability >= decision_threshold),
        "decision_threshold": round(float(decision_threshold), 4),
        "risk_bucket": bucket,
        "estimated_12m_revenue": round(float(estimated_12m_revenue), 2),
        "revenue_at_risk": round(revenue_at_risk, 2),
        "recommended_action": recommended_action(bucket, revenue_at_risk),
    }


def predict_customers(customer_payloads, artifacts=None):
    if not isinstance(customer_payloads, list) or not customer_payloads:
        raise ValueError("At least one customer payload is required.")
    artifacts = artifacts or load_artifacts()
    customers = [validate_customer_payload(payload) for payload in customer_payloads]
    df = pd.DataFrame(customers)
    X = artifacts["preprocessor"].transform(df)

    churn_probabilities = artifacts["churn_model"].predict_proba(X)
    estimated_revenues = artifacts["clv_model"].predict(X)
    if not np.isfinite(churn_probabilities).all() or not np.isfinite(estimated_revenues).all():
        raise ValueError("Model produced a non-finite prediction.")

    threshold = artifacts["decision_threshold"]
    return [
        _format_prediction(customer, churn_probability, revenue, threshold)
        for customer, churn_probability, revenue in zip(
            customers, churn_probabilities, estimated_revenues
        )
    ]


def predict_customer(customer_payload, artifacts=None):
    return predict_customers([customer_payload], artifacts=artifacts)[0]


def predict_file(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.suffix.lower() == ".csv":
        frame = pd.read_csv(input_path, keep_default_na=False)
        payloads = frame.to_dict(orient="records")
    elif input_path.suffix.lower() == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8-sig"))
        payloads = payload.get("customers") if isinstance(payload, dict) else payload
    else:
        raise ValueError("Batch input must be a .csv or .json file.")

    results = predict_customers(payloads)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        pd.DataFrame(results).to_csv(output_path, index=False)
    elif output_path.suffix.lower() == ".json":
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        raise ValueError("Batch output must be a .csv or .json file.")
    return results
