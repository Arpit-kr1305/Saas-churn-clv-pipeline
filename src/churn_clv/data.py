import numpy as np
import pandas as pd

from churn_clv.config import (
    CHURN_TARGET,
    N_CUSTOMERS,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TEST_SIZE,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    ensure_dirs,
)
from churn_clv.validation import validate_training_data


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def generate_saas_customer_data(n_customers=N_CUSTOMERS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    plans = rng.choice(["basic", "pro", "enterprise"], size=n_customers, p=[0.52, 0.34, 0.14])
    contract_type = rng.choice(["monthly", "annual"], size=n_customers, p=[0.62, 0.38])
    region = rng.choice(["NA", "EU", "APAC", "LATAM"], size=n_customers, p=[0.42, 0.25, 0.24, 0.09])

    plan_base = np.select(
        [plans == "basic", plans == "pro", plans == "enterprise"],
        [79, 349, 1399],
    )
    seats = np.select(
        [plans == "basic", plans == "pro", plans == "enterprise"],
        [
            rng.integers(1, 6, size=n_customers),
            rng.integers(3, 24, size=n_customers),
            rng.integers(15, 180, size=n_customers),
        ],
    )
    signup_months_ago = rng.integers(1, 61, size=n_customers)
    monthly_spend = np.maximum(35, plan_base + seats * rng.normal(18, 7, size=n_customers))
    monthly_spend *= rng.normal(1.0, 0.16, size=n_customers)
    monthly_spend = monthly_spend.round(2)

    feature_adoption_score = np.clip(rng.beta(2.4, 2.1, size=n_customers), 0, 1)
    usage_days_30d = np.clip((feature_adoption_score * 24 + rng.normal(0, 5, size=n_customers)).round(), 0, 30).astype(int)
    logins_30d = np.clip(usage_days_30d * rng.normal(3.1, 1.2, size=n_customers), 0, 220).round().astype(int)
    support_tickets_90d = rng.poisson(lam=np.clip(5.5 - feature_adoption_score * 3.0 + (plans == "enterprise") * 1.2, 0.5, 8))
    nps_score = np.clip((feature_adoption_score * 7 + rng.normal(2, 2, size=n_customers)).round(), 0, 10).astype(int)
    invoices_late_12m = rng.poisson(lam=np.where(contract_type == "monthly", 1.7, 0.7))
    discount_pct = np.clip(rng.normal(8, 7, size=n_customers), 0, 35).round(1)
    expansion_mrr_90d = np.maximum(0, rng.normal(45, 90, size=n_customers) * (feature_adoption_score > 0.6))
    last_login_days = np.clip((30 - usage_days_30d + rng.normal(3, 5, size=n_customers)).round(), 0, 90).astype(int)

    monthly_contract = (contract_type == "monthly").astype(float)
    enterprise = (plans == "enterprise").astype(float)
    basic = (plans == "basic").astype(float)

    churn_logit = (
        -1.85
        + 0.34 * monthly_contract
        + 0.09 * support_tickets_90d
        + 0.18 * invoices_late_12m
        + 0.038 * last_login_days
        - 0.075 * usage_days_30d
        - 1.85 * feature_adoption_score
        - 0.13 * nps_score
        - 0.22 * enterprise
        + 0.20 * basic
        + rng.normal(0, 0.45, size=n_customers)
    )
    churn_probability = sigmoid(churn_logit)
    churned = rng.binomial(1, churn_probability)

    expected_retention_months = np.clip(12 * (1 - churn_probability) + rng.normal(0, 1.3, size=n_customers), 0.5, 12)
    expansion_factor = 1 + (expansion_mrr_90d / np.maximum(monthly_spend, 1)) * 0.45
    next_12m_revenue = monthly_spend * expected_retention_months * expansion_factor
    next_12m_revenue *= np.where(churned == 1, rng.uniform(0.1, 0.45, size=n_customers), rng.uniform(0.86, 1.18, size=n_customers))
    next_12m_revenue = np.maximum(0, next_12m_revenue).round(2)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "signup_months_ago": signup_months_ago,
            "plan": plans,
            "monthly_spend": monthly_spend,
            "seats": seats,
            "support_tickets_90d": support_tickets_90d,
            "usage_days_30d": usage_days_30d,
            "logins_30d": logins_30d,
            "feature_adoption_score": feature_adoption_score.round(3),
            "nps_score": nps_score,
            "invoices_late_12m": invoices_late_12m,
            "contract_type": contract_type,
            "region": region,
            "discount_pct": discount_pct,
            "expansion_mrr_90d": expansion_mrr_90d.round(2),
            "last_login_days": last_login_days,
            "churn_probability_true": churn_probability.round(4),
            "churned": churned,
            "next_12m_revenue": next_12m_revenue,
        }
    )


def save_raw_dataset(force=False):
    ensure_dirs()
    if RAW_DATA_PATH.exists() and not force:
        df = pd.read_csv(RAW_DATA_PATH, keep_default_na=False)
        return validate_training_data(df)
    df = generate_saas_customer_data()
    validate_training_data(df)
    df.to_csv(RAW_DATA_PATH, index=False)
    return df


def train_test_split(df, test_size=TEST_SIZE, seed=RANDOM_SEED, stratify_column=CHURN_TARGET):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if len(df) < 2:
        raise ValueError("At least two rows are required for a train/test split.")

    rng = np.random.default_rng(seed)
    if stratify_column and stratify_column in df.columns:
        test_parts = []
        train_parts = []
        for _, group in df.groupby(stratify_column, sort=True):
            indices = rng.permutation(group.index.to_numpy())
            test_count = max(1, int(round(len(indices) * test_size)))
            if len(indices) > 1:
                test_count = min(test_count, len(indices) - 1)
            test_parts.extend(indices[:test_count])
            train_parts.extend(indices[test_count:])
        test_idx = rng.permutation(test_parts)
        train_idx = rng.permutation(train_parts)
    else:
        indices = rng.permutation(df.index.to_numpy())
        test_count = max(1, int(round(len(df) * test_size)))
        test_count = min(test_count, len(df) - 1)
        test_idx = indices[:test_count]
        train_idx = indices[test_count:]
    return df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)


def prepare_datasets(force=False):
    df = save_raw_dataset(force=force)
    train_df, test_df = train_test_split(df)
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)
    return train_df, test_df
