import argparse
import json
import sys
from pathlib import Path

from churn_clv.api import run_server
from churn_clv.config import METRICS_PATH
from churn_clv.pipeline import print_metrics, train_pipeline
from churn_clv.predict import predict_customer, predict_file


def main():
    parser = argparse.ArgumentParser(description="SaaS churn and CLV ML pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Generate data, train models, and save artifacts")
    train_parser.add_argument("--force-data", action="store_true", help="Regenerate synthetic dataset")

    predict_parser = subparsers.add_parser("predict", help="Score one customer JSON file")
    predict_parser.add_argument("--input", required=True, help="Path to customer JSON")

    batch_parser = subparsers.add_parser("batch", help="Score customers from a CSV or JSON file")
    batch_parser.add_argument("--input", required=True, help="Input .csv or .json path")
    batch_parser.add_argument("--output", required=True, help="Output .csv or .json path")

    subparsers.add_parser("metrics", help="Print the latest saved model metrics")

    serve_parser = subparsers.add_parser("serve", help="Start lightweight prediction API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", default=8088, type=int)

    args = parser.parse_args()

    try:
        if args.command == "train":
            metrics = train_pipeline(force_data=args.force_data)
            print_metrics(metrics)
        elif args.command == "predict":
            payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
            print(json.dumps(predict_customer(payload), indent=2))
        elif args.command == "batch":
            results = predict_file(args.input, args.output)
            print(
                json.dumps(
                    {"scored_rows": len(results), "output": str(Path(args.output).resolve())},
                    indent=2,
                )
            )
        elif args.command == "metrics":
            if not METRICS_PATH.exists():
                raise FileNotFoundError("Metrics not found. Run: python src/run_pipeline.py train")
            print(METRICS_PATH.read_text(encoding="utf-8"))
        elif args.command == "serve":
            run_server(host=args.host, port=args.port)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
