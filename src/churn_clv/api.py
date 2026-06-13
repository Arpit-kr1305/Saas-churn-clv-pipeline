import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from churn_clv.config import ARTIFACT_PATH
from churn_clv.predict import load_artifacts, predict_customer
from churn_clv.validation import ValidationError


MAX_REQUEST_BYTES = 1_000_000


class ChurnCLVHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, payload):
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "saas-churn-clv",
                    "artifacts_ready": ARTIFACT_PATH.exists(),
                },
            )
            return
        self._send_json(404, {"error": "Not found", "available_routes": ["/health", "/predict"]})

    def do_POST(self):
        if urlsplit(self.path).path != "/predict":
            self._send_json(404, {"error": "Not found", "available_routes": ["/health", "/predict"]})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                raise ValidationError("Request body is required.")
            if length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request body is too large."})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8-sig"))
            result = predict_customer(payload)
            self._send_json(200, result)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid UTF-8 JSON."})
        except ValidationError as exc:
            self._send_json(422, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(503, {"error": str(exc)})
        except Exception:
            self._send_json(500, {"error": "Prediction failed."})

    def log_message(self, format, *args):
        return


def run_server(host="127.0.0.1", port=8088):
    load_artifacts()
    server = ThreadingHTTPServer((host, port), ChurnCLVHandler)
    print(f"SaaS Churn & CLV API running at http://{host}:{port}")
    print("Routes: GET /health, POST /predict")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()
