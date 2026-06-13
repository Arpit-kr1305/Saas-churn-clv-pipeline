from dataclasses import dataclass

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


@dataclass
class LogisticRegressionGD:
    learning_rate: float = 0.08
    epochs: int = 1800
    l2: float = 0.001
    weights: list | None = None
    bias: float = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must be non-empty and have compatible shapes.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values.")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Logistic regression targets must contain only 0 and 1.")
        y = y.astype(float)
        n_samples, n_features = X.shape
        weights = np.zeros(n_features)
        bias = 0.0

        for _ in range(self.epochs):
            logits = X @ weights + bias
            probs = sigmoid(logits)
            error = probs - y
            grad_w = (X.T @ error) / n_samples + self.l2 * weights
            grad_b = float(error.mean())
            weights -= self.learning_rate * grad_w
            bias -= self.learning_rate * grad_b

        self.weights = weights.tolist()
        self.bias = float(bias)
        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise ValueError("LogisticRegressionGD must be fitted before prediction.")
        X = np.asarray(X, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(weights):
            raise ValueError("Feature matrix shape does not match the churn model.")
        return sigmoid(X @ weights + self.bias)

    def to_dict(self):
        return {
            "type": "LogisticRegressionGD",
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload):
        return cls(
            learning_rate=payload["learning_rate"],
            epochs=payload["epochs"],
            l2=payload["l2"],
            weights=payload["weights"],
            bias=payload["bias"],
        )


@dataclass
class RidgeRegressor:
    alpha: float = 2.0
    weights: list | None = None
    bias: float = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must be non-empty and have compatible shapes.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values.")
        y = y.astype(float)
        ones = np.ones((X.shape[0], 1))
        X_aug = np.hstack([ones, X])
        penalty = self.alpha * np.eye(X_aug.shape[1])
        penalty[0, 0] = 0.0
        params = np.linalg.pinv(X_aug.T @ X_aug + penalty) @ X_aug.T @ y
        self.bias = float(params[0])
        self.weights = params[1:].tolist()
        return self

    def predict(self, X):
        if self.weights is None:
            raise ValueError("RidgeRegressor must be fitted before prediction.")
        X = np.asarray(X, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(weights):
            raise ValueError("Feature matrix shape does not match the CLV model.")
        return np.maximum(0, X @ weights + self.bias)

    def to_dict(self):
        return {
            "type": "RidgeRegressor",
            "alpha": self.alpha,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload):
        return cls(alpha=payload["alpha"], weights=payload["weights"], bias=payload["bias"])
