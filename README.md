# SaaS Churn and Customer Value Prediction

I built this project to explore a common problem for subscription businesses: finding customers who may leave and estimating how much future revenue each customer could bring in.

The project uses customer details such as plan type, monthly spending, product usage, support tickets, late invoices, and recent activity. It gives two main predictions:

- The chance that a customer will cancel their subscription.
- The estimated revenue from that customer over the next 12 months.

It also turns the prediction into something easier to act on, such as a risk level, the amount of revenue at risk, and a suggested next step.

## Why I Made This

A churn probability by itself is not always useful. A company also needs to know whether the customer is valuable and what action should be taken.

For example, losing a small account and losing a large enterprise account are very different problems. This project combines churn risk with expected customer value so that important accounts can be handled first.

## What the Project Can Do

- Create a sample SaaS customer dataset.
- Clean and validate the data before training.
- Create extra features from customer activity and account health.
- Train a churn prediction model.
- Train a model that estimates 12-month customer revenue.
- Save the trained models so they can be used later.
- Predict one customer from a JSON file.
- Predict many customers from a CSV or JSON file.
- Serve predictions through a small HTTP API.
- Run automated tests for the main parts of the project.

The churn model is logistic regression trained with gradient descent. The revenue model uses ridge regression. I implemented these with NumPy instead of using a large machine learning framework.

## Tools Used

- Python
- NumPy
- Pandas
- Python's built-in HTTP server
- JSON and CSV files
- `unittest`

## Project Layout

```text
saas_churn_clv_pipeline/
  artifacts/               Saved models and model results
  data/
    raw/                   Original generated customer data
    processed/             Training, test, and scored data
  src/
    churn_clv/
      api.py               HTTP API
      config.py            Project settings and file paths
      data.py              Data generation and splitting
      features.py          Feature preparation
      metrics.py           Model evaluation
      models.py            Churn and revenue models
      pipeline.py          Training pipeline
      predict.py           Single and batch predictions
      validation.py        Input checks
    run_pipeline.py        Command-line entry point
  tests/
    test_pipeline.py
  sample_customer.json
  requirements.txt
  pyproject.toml
```

## Getting Started

Create a virtual environment and install the project:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

### Train the Models

```powershell
python src/run_pipeline.py train
```

This prepares the data, trains both models, evaluates them, and saves the results inside the `artifacts` folder.

Use `--force-data` when you want to generate the sample dataset again:

```powershell
python src/run_pipeline.py train --force-data
```

### Predict One Customer

A sample customer is already included in `sample_customer.json`.

```powershell
python src/run_pipeline.py predict --input sample_customer.json
```

Example output:

```json
{
  "customer_id": "CUST-DEMO-001",
  "churn_probability": 0.1766,
  "churn_prediction": false,
  "decision_threshold": 0.2,
  "risk_bucket": "low",
  "estimated_12m_revenue": 2757.74,
  "revenue_at_risk": 487.05,
  "recommended_action": "Monitor account health and continue lifecycle nurture"
}
```

### Predict Many Customers

The batch command accepts a CSV file or a JSON list:

```powershell
python src/run_pipeline.py batch `
  --input data/raw/saas_customers.csv `
  --output artifacts/customer_scores.csv
```

### View the Latest Results

```powershell
python src/run_pipeline.py metrics
```

The current saved model results are:

- Churn ROC-AUC: `0.8124`
- Churn F1 score: `0.4032`
- Revenue model R2: `0.8502`
- Revenue model WAPE: `24.14%`

These results come from generated data, so they should be treated as a demonstration rather than proof of real business performance.

## Running the API

Start the server:

```powershell
python src/run_pipeline.py serve
```

It runs locally at `http://127.0.0.1:8088`.

Check that it is running:

```powershell
curl http://127.0.0.1:8088/health
```

Send a prediction request:

```powershell
curl -X POST http://127.0.0.1:8088/predict `
  -H "Content-Type: application/json" `
  --data-binary "@sample_customer.json"
```

## Understanding the Result

- `churn_probability`: How likely the customer is to leave.
- `churn_prediction`: Whether the probability is above the model's chosen cutoff.
- `decision_threshold`: The cutoff used for the churn decision.
- `risk_bucket`: A simple low, medium, or high risk label.
- `estimated_12m_revenue`: Expected customer revenue for the next year.
- `revenue_at_risk`: Expected revenue multiplied by the churn probability.
- `recommended_action`: A basic suggestion for the customer success team.

## Running the Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover data generation, validation, feature preparation, model behavior, metrics, and prediction output.

## A Note About the Data

The customer data in this repository is generated for learning and demonstration. It does not contain real customer information.

For real use, I would replace the generated data with actual subscription, billing, support, and product usage data. I would also monitor the model over time because customer behavior and churn patterns can change.
