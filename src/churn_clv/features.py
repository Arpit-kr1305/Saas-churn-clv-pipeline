from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn_clv.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def add_business_features(df):
    out = df.copy()
    seats = out["seats"].clip(lower=1)
    out["support_ticket_rate"] = out["support_tickets_90d"] / np.maximum(out["signup_months_ago"], 1)
    out["usage_per_seat"] = out["logins_30d"] / seats
    out["spend_per_seat"] = out["monthly_spend"] / seats
    out["inactivity_ratio"] = out["last_login_days"] / 30.0
    out["account_health_score"] = (
        0.35 * out["feature_adoption_score"]
        + 0.25 * (out["usage_days_30d"] / 30.0)
        + 0.20 * (out["nps_score"] / 10.0)
        + 0.20 * np.clip(out["expansion_mrr_90d"] / np.maximum(out["monthly_spend"], 1), 0, 1)
    )
    return out


@dataclass
class FeaturePreprocessor:
    numeric_means: dict | None = None
    numeric_stds: dict | None = None
    categories: dict | None = None
    feature_names: list | None = None

    def fit(self, df):
        framed = add_business_features(df)
        self.numeric_means = {
            col: float(pd.to_numeric(framed[col], errors="coerce").mean())
            for col in NUMERIC_FEATURES
        }
        self.numeric_stds = {}
        for col in NUMERIC_FEATURES:
            std = float(pd.to_numeric(framed[col], errors="coerce").std(ddof=0))
            self.numeric_stds[col] = std if std > 1e-9 else 1.0
        self.categories = {
            col: sorted(framed[col].fillna("unknown").astype(str).unique().tolist())
            for col in CATEGORICAL_FEATURES
        }
        self.feature_names = self._feature_names()
        return self

    def transform(self, df):
        if self.numeric_means is None or self.numeric_stds is None or self.categories is None:
            raise ValueError("FeaturePreprocessor must be fitted before transform.")
        framed = add_business_features(df)
        columns = []

        for col in NUMERIC_FEATURES:
            values = pd.to_numeric(framed[col], errors="coerce").fillna(self.numeric_means[col])
            columns.append(((values - self.numeric_means[col]) / self.numeric_stds[col]).to_numpy())

        for col in CATEGORICAL_FEATURES:
            series = framed[col].fillna("unknown").astype(str)
            for category in self.categories[col]:
                columns.append((series == category).astype(float).to_numpy())

        matrix = np.vstack(columns).T.astype(float)
        if not np.isfinite(matrix).all():
            raise ValueError("Feature matrix contains non-finite values.")
        return matrix

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def _feature_names(self):
        names = list(NUMERIC_FEATURES)
        for col in CATEGORICAL_FEATURES:
            for category in self.categories[col]:
                names.append(f"{col}__{category}")
        return names

    def to_dict(self):
        return {
            "numeric_means": self.numeric_means,
            "numeric_stds": self.numeric_stds,
            "categories": self.categories,
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, payload):
        instance = cls(
            numeric_means=payload["numeric_means"],
            numeric_stds=payload["numeric_stds"],
            categories=payload["categories"],
            feature_names=payload["feature_names"],
        )
        expected_names = instance._feature_names()
        if instance.feature_names != expected_names:
            raise ValueError("Artifact feature names do not match the preprocessor schema.")
        return instance
