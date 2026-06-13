import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_clv.data import generate_saas_customer_data, train_test_split
from churn_clv.features import FeaturePreprocessor
from churn_clv.metrics import classification_metrics, regression_metrics, roc_auc_score
from churn_clv.models import LogisticRegressionGD, RidgeRegressor
from churn_clv.predict import predict_customer, predict_customers, predict_file, risk_bucket
from churn_clv.validation import ValidationError, validate_customer_payload, validate_training_data


CUSTOMER = {
    "customer_id": "CUST-TEST-001",
    "signup_months_ago": 18,
    "plan": "pro",
    "monthly_spend": 420.0,
    "seats": 9,
    "support_tickets_90d": 8,
    "usage_days_30d": 9,
    "logins_30d": 28,
    "feature_adoption_score": 0.42,
    "nps_score": 3,
    "invoices_late_12m": 3,
    "contract_type": "monthly",
    "region": "NA",
    "discount_pct": 12.0,
    "expansion_mrr_90d": 0.0,
    "last_login_days": 14,
}


def fitted_artifacts():
    rows = [
        CUSTOMER,
        {
            **CUSTOMER,
            "customer_id": "CUST-TEST-002",
            "plan": "enterprise",
            "contract_type": "annual",
            "region": "EU",
            "feature_adoption_score": 0.9,
        },
    ]
    preprocessor = FeaturePreprocessor().fit(pd.DataFrame(rows))
    feature_count = len(preprocessor.feature_names)
    return {
        "preprocessor": preprocessor,
        "churn_model": LogisticRegressionGD(
            weights=[0.0] * feature_count,
            bias=math.log(0.6 / 0.4),
        ),
        "clv_model": RidgeRegressor(weights=[0.0] * feature_count, bias=10_000.0),
        "decision_threshold": 0.55,
    }


class DataTests(unittest.TestCase):
    def test_generated_data_is_deterministic_and_valid(self):
        first = generate_saas_customer_data(n_customers=200, seed=7)
        second = generate_saas_customer_data(n_customers=200, seed=7)
        pd.testing.assert_frame_equal(first, second)
        validate_training_data(first)
        self.assertEqual(set(first["region"].unique()), {"NA", "EU", "APAC", "LATAM"})

    def test_stratified_split_preserves_rows_and_classes(self):
        frame = generate_saas_customer_data(n_customers=500, seed=8)
        train, test = train_test_split(frame, test_size=0.2, seed=9)
        self.assertEqual(len(train) + len(test), len(frame))
        self.assertFalse(set(train["customer_id"]) & set(test["customer_id"]))
        self.assertEqual(set(train["churned"]), {0, 1})
        self.assertEqual(set(test["churned"]), {0, 1})

    def test_csv_na_region_can_be_preserved(self):
        frame = generate_saas_customer_data(n_customers=50, seed=10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "customers.csv"
            frame.to_csv(path, index=False)
            restored = pd.read_csv(path, keep_default_na=False)
        self.assertFalse(restored["region"].isna().any())
        self.assertIn("NA", set(restored["region"]))


class ValidationTests(unittest.TestCase):
    def test_payload_is_normalized(self):
        cleaned = validate_customer_payload(
            {**CUSTOMER, "plan": " PRO ", "contract_type": "Annual", "region": "na"}
        )
        self.assertEqual(cleaned["plan"], "pro")
        self.assertEqual(cleaned["contract_type"], "annual")
        self.assertEqual(cleaned["region"], "NA")

    def test_missing_and_out_of_range_values_fail(self):
        with self.assertRaisesRegex(ValidationError, "Missing required fields"):
            validate_customer_payload({"customer_id": "x"})
        with self.assertRaisesRegex(ValidationError, "usage_days_30d"):
            validate_customer_payload({**CUSTOMER, "usage_days_30d": 31})


class ModelAndMetricTests(unittest.TestCase):
    def test_models_fit_simple_signals(self):
        X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        classifier = LogisticRegressionGD(epochs=1000).fit(X, np.array([0, 0, 1, 1]))
        probabilities = classifier.predict_proba(X)
        self.assertLess(probabilities[0], 0.5)
        self.assertGreater(probabilities[-1], 0.5)

        regressor = RidgeRegressor(alpha=0.01).fit(X, np.array([0.0, 1.0, 3.0, 4.0]))
        self.assertLess(np.abs(regressor.predict(X) - np.array([0.0, 1.0, 3.0, 4.0])).mean(), 0.1)

    def test_metrics_cover_perfect_predictions_and_ties(self):
        classification = classification_metrics(
            np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
        )
        self.assertEqual(classification["f1"], 1.0)
        self.assertEqual(roc_auc_score(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)

        regression = regression_metrics(np.array([100.0, 200.0]), np.array([100.0, 200.0]))
        self.assertEqual(regression["rmse"], 0.0)
        self.assertEqual(regression["wape_pct"], 0.0)


class PredictionTests(unittest.TestCase):
    def test_prediction_uses_artifact_threshold(self):
        result = predict_customer(CUSTOMER, artifacts=fitted_artifacts())
        self.assertTrue(result["churn_prediction"])
        self.assertEqual(result["risk_bucket"], "medium")
        self.assertEqual(result["decision_threshold"], 0.55)
        self.assertEqual(result["estimated_12m_revenue"], 10_000.0)
        self.assertEqual(result["revenue_at_risk"], 6_000.0)

    def test_batch_prediction_and_file_output(self):
        artifacts = fitted_artifacts()
        results = predict_customers(
            [CUSTOMER, {**CUSTOMER, "customer_id": "CUST-TEST-003"}],
            artifacts=artifacts,
        )
        self.assertEqual(len(results), 2)

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "customers.json"
            output_path = Path(directory) / "scores.json"
            input_path.write_text(json.dumps([CUSTOMER]), encoding="utf-8")

            with patch("churn_clv.predict.load_artifacts", return_value=artifacts):
                written = predict_file(input_path, output_path)
            restored = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(written, restored)
        self.assertEqual(restored[0]["customer_id"], CUSTOMER["customer_id"])

    def test_risk_buckets_align_with_decision_threshold(self):
        self.assertEqual(risk_bucket(0.2, 0.3), "low")
        self.assertEqual(risk_bucket(0.3, 0.3), "medium")
        self.assertEqual(risk_bucket(0.7, 0.3), "high")


if __name__ == "__main__":
    unittest.main()
