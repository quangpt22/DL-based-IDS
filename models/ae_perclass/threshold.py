
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve


def select_threshold(
    y_val,
    predictions,
    suspicious_scores,
    min_proxy_samples=30
):

    y_val = np.asarray(y_val)
    predictions = np.asarray(predictions)

    scores = np.asarray(
        suspicious_scores,
        dtype=np.float64
    )

    if not (
        len(y_val) == len(predictions) == len(scores)
    ):
        raise ValueError("Input length mismatch.")

    if len(scores) == 0:
        raise ValueError("Empty validation set.")

    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite suspicious scores.")

    # Positive proxy: incorrectly classified flows
    # Negative proxy: correctly classified flows

    proxy_labels = (
        predictions != y_val
    ).astype(np.int64)

    n_positive = int(np.sum(proxy_labels == 1))
    n_negative = int(np.sum(proxy_labels == 0))

    # ==========================================
    # 1. FALLBACK FOR SMALL PROXY GROUPS
    # ==========================================

    if (
        n_positive < min_proxy_samples
        or n_negative < min_proxy_samples
    ):

        warnings.warn(
            "Insufficient validation proxy samples. "
            "Using conservative fallback threshold."
        )

        reference_scores = scores[proxy_labels == 0]

        if len(reference_scores) == 0:
            reference_scores = scores

        threshold = float(np.max(reference_scores))

        method = "max_reference_validation_score"

    # ==========================================
    # 2. YOUDEN'S J
    # ==========================================

    else:

        fpr, tpr, thresholds = roc_curve(
            proxy_labels,
            scores,
            drop_intermediate=False
        )

        j_scores = tpr - fpr

        best_index = int(np.argmax(j_scores))

        roc_threshold = thresholds[best_index]

        if not np.isfinite(roc_threshold):

            threshold = float(np.max(scores))

        else:

            # ROC uses >= while project uses >
            threshold = float(
                np.nextafter(
                    roc_threshold,
                    -np.inf
                )
            )

        method = "youden_j"

    # ==========================================
    # 3. VALIDATION PROXY METRICS
    # ==========================================

    flagged = scores > threshold

    proxy_tpr = (
        float(np.mean(flagged[proxy_labels == 1]))
        if n_positive > 0 else None
    )

    proxy_fpr = (
        float(np.mean(flagged[proxy_labels == 0]))
        if n_negative > 0 else None
    )

    proxy_j = (
        proxy_tpr - proxy_fpr
        if proxy_tpr is not None
        and proxy_fpr is not None
        else None
    )

    result = {
        "threshold": threshold,
        "method": method,
        "n_positive_proxy": n_positive,
        "n_negative_proxy": n_negative,
        "proxy_tpr": proxy_tpr,
        "proxy_fpr": proxy_fpr,
        "proxy_youden_j": proxy_j,
        "validation_flag_rate": float(np.mean(flagged))
    }

    return threshold, result


# ==========================================
# 4. APPLY THRESHOLD
# ==========================================

def apply_threshold(
    predictions,
    suspicious_scores,
    threshold,
    suspicious_id=-1
):

    predictions = np.asarray(
        predictions,
        dtype=np.int64
    ).copy()

    scores = np.asarray(suspicious_scores)

    if len(predictions) != len(scores):
        raise ValueError("Input length mismatch.")

    flagged = scores > threshold

    predictions[flagged] = suspicious_id

    return predictions, flagged


# ==========================================
# 5. SAVE THRESHOLD
# ==========================================

def save_threshold(directory, result):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        directory / "threshold.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )


# ==========================================
# 6. LOAD THRESHOLD
# ==========================================

def load_threshold(directory):

    directory = Path(directory)

    with open(
        directory / "threshold.json",
        "r",
        encoding="utf-8"
    ) as f:

        result = json.load(f)

    return float(result["threshold"]), result
