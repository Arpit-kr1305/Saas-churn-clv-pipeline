from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

RAW_DATA_PATH = RAW_DIR / "saas_customers.csv"
TRAIN_DATA_PATH = PROCESSED_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DIR / "test.csv"
ARTIFACT_PATH = ARTIFACT_DIR / "model_artifacts.json"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

RANDOM_SEED = 42
N_CUSTOMERS = 5000
TEST_SIZE = 0.2
ARTIFACT_VERSION = 1

CHURN_TARGET = "churned"
CLV_TARGET = "next_12m_revenue"

CATEGORICAL_FEATURES = ["plan", "contract_type", "region"]
RAW_NUMERIC_FEATURES = [
    "signup_months_ago",
    "monthly_spend",
    "seats",
    "support_tickets_90d",
    "usage_days_30d",
    "logins_30d",
    "feature_adoption_score",
    "nps_score",
    "invoices_late_12m",
    "discount_pct",
    "expansion_mrr_90d",
    "last_login_days",
]
RAW_FEATURES = [
    "signup_months_ago",
    "plan",
    "monthly_spend",
    "seats",
    "support_tickets_90d",
    "usage_days_30d",
    "logins_30d",
    "feature_adoption_score",
    "nps_score",
    "invoices_late_12m",
    "contract_type",
    "region",
    "discount_pct",
    "expansion_mrr_90d",
    "last_login_days",
]
NUMERIC_FEATURES = [
    *RAW_NUMERIC_FEATURES,
    "support_ticket_rate",
    "usage_per_seat",
    "spend_per_seat",
    "inactivity_ratio",
    "account_health_score",
]


def ensure_dirs():
    for path in [RAW_DIR, PROCESSED_DIR, ARTIFACT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
