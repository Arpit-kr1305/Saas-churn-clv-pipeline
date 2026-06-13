import numpy as np


def classification_metrics(y_true, y_prob, threshold=0.5):
    y_true = y_true.astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    brier = float(np.mean((y_prob - y_true) ** 2))

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(brier, 4),
        "threshold": threshold,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def best_f1_threshold(y_true, y_prob):
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.1, 0.9, 81):
        score = classification_metrics(y_true, y_prob, threshold=float(threshold))["f1"]
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return round(best_threshold, 3)


def roc_auc_score(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)

    unique_scores, inverse, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    for idx, _ in enumerate(unique_scores):
        if counts[idx] > 1:
            tied = inverse == idx
            ranks[tied] = ranks[tied].mean()

    rank_sum_pos = ranks[pos].sum()
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def regression_metrics(y_true, y_pred):
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    residuals = y_true - y_pred
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals**2)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    mape = float(np.mean(np.abs(residuals) / np.maximum(y_true, 1)) * 100)
    wape = float(np.sum(np.abs(residuals)) / max(np.sum(np.abs(y_true)), 1) * 100)
    median_ae = float(np.median(np.abs(residuals)))

    return {
        "mae": round(mae, 2),
        "median_ae": round(median_ae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
        "wape_pct": round(wape, 2),
    }
