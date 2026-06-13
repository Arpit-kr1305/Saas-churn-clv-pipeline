import math
from numbers import Integral, Real

import numpy as np
import pandas as pd

from churn_clv.config import (
    CATEGORICAL_FEATURES,
    CHURN_TARGET,
    CLV_TARGET,
    RAW_FEATURES,
)


class ValidationError(ValueError):
    """Raised when training or inference data violates the project schema."""


CATEGORY_VALUES = {
    "plan": {"basic", "pro", "enterprise"},
    "contract_type": {"monthly", "annual"},
    "region": {"NA", "EU", "APAC", "LATAM"},
}

NUMERIC_RULES = {
    "signup_months_ago": (0, None, True),
    "monthly_spend": (0, None, False),
    "seats": (1, None, True),
    "support_tickets_90d": (0, None, True),
    "usage_days_30d": (0, 30, True),
    "logins_30d": (0, None, True),
    "feature_adoption_score": (0, 1, False),
    "nps_score": (0, 10, True),
    "invoices_late_12m": (0, None, True),
    "discount_pct": (0, 100, False),
    "expansion_mrr_90d": (0, None, False),
    "last_login_days": (0, None, True),
}


def _clean_category(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"'{name}' must be a non-empty string.")
    cleaned = value.strip()
    cleaned = cleaned.upper() if name == "region" else cleaned.lower()
    if cleaned not in CATEGORY_VALUES[name]:
        allowed = ", ".join(sorted(CATEGORY_VALUES[name]))
        raise ValidationError(f"'{name}' must be one of: {allowed}.")
    return cleaned


def _clean_number(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"'{name}' must be a number.")
    cleaned = float(value)
    if not math.isfinite(cleaned):
        raise ValidationError(f"'{name}' must be finite.")

    minimum, maximum, integer_only = NUMERIC_RULES[name]
    if cleaned < minimum or (maximum is not None and cleaned > maximum):
        upper = f" and <= {maximum}" if maximum is not None else ""
        raise ValidationError(f"'{name}' must be >= {minimum}{upper}.")
    if integer_only and not cleaned.is_integer():
        raise ValidationError(f"'{name}' must be an integer.")
    return int(cleaned) if integer_only else cleaned


def validate_customer_payload(payload):
    if not isinstance(payload, dict):
        raise ValidationError("Prediction payload must be a JSON object.")

    missing = [name for name in RAW_FEATURES if name not in payload]
    if missing:
        raise ValidationError(f"Missing required fields: {', '.join(missing)}.")

    cleaned = {}
    customer_id = payload.get("customer_id", "unknown")
    if customer_id is not None and not isinstance(customer_id, (str, Integral)):
        raise ValidationError("'customer_id' must be a string or integer.")
    cleaned["customer_id"] = str(customer_id if customer_id is not None else "unknown")

    for name in RAW_FEATURES:
        if name in CATEGORICAL_FEATURES:
            cleaned[name] = _clean_category(name, payload[name])
        else:
            cleaned[name] = _clean_number(name, payload[name])
    return cleaned


def validate_training_data(df):
    required = ["customer_id", *RAW_FEATURES, CHURN_TARGET, CLV_TARGET]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValidationError(f"Training data is missing columns: {', '.join(missing)}.")
    if df.empty:
        raise ValidationError("Training data must contain at least one row.")
    if df[required].isna().any().any():
        columns = df[required].columns[df[required].isna().any()].tolist()
        raise ValidationError(f"Training data contains missing values in: {', '.join(columns)}.")
    if df["customer_id"].astype(str).duplicated().any():
        raise ValidationError("Training data contains duplicate customer_id values.")

    for name, allowed in CATEGORY_VALUES.items():
        values = set(df[name].astype(str).unique())
        invalid = sorted(values - allowed)
        if invalid:
            raise ValidationError(f"Training data has invalid {name} values: {invalid}.")

    for name, (minimum, maximum, integer_only) in NUMERIC_RULES.items():
        values = pd.to_numeric(df[name], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValidationError(f"Training column '{name}' must contain finite numbers.")
        if (values < minimum).any() or (maximum is not None and (values > maximum).any()):
            raise ValidationError(f"Training column '{name}' contains out-of-range values.")
        if integer_only and not np.equal(values, np.floor(values)).all():
            raise ValidationError(f"Training column '{name}' must contain integers.")

    churn_values = set(pd.to_numeric(df[CHURN_TARGET], errors="coerce").unique())
    if not churn_values.issubset({0, 1}):
        raise ValidationError(f"'{CHURN_TARGET}' must contain only 0 and 1.")
    revenue = pd.to_numeric(df[CLV_TARGET], errors="coerce")
    if revenue.isna().any() or not np.isfinite(revenue.to_numpy(dtype=float)).all() or (revenue < 0).any():
        raise ValidationError(f"'{CLV_TARGET}' must contain finite non-negative values.")
    return df
