import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def select_threshold_youden(y_true_val, y_pred_val, val_scores, min_count: int = 30):
    proxy_pos = (y_pred_val != y_true_val).astype(np.int64)
    n_pos = int(np.sum(proxy_pos == 1))
    n_neg = int(np.sum(proxy_pos == 0))

    warning = None
    if n_pos < min_count or n_neg < min_count:
        warning = (
            f"Too few samples for Youden's J (pos={n_pos}, neg={n_neg} < {min_count}); "
            "falling back to 95th percentile of val scores."
        )
        return float(np.percentile(val_scores, 95)), warning

    fpr, tpr, thresholds = roc_curve(proxy_pos, val_scores)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thr = float(thresholds[best_idx])
    if not np.isfinite(thr):
        thr = float(np.max(val_scores))
    thr = float(np.nextafter(thr, -np.inf))
    return thr, warning


def _predict_and_score(model, X: np.ndarray, score_method: str = "max_prob"):
    if score_method == "energy":
        logits = model.predict_logits(X)
        pred = model.classes_[np.argmax(logits, axis=1)]
        m = np.max(logits, axis=1, keepdims=True)
        scores = -(m.squeeze(1) + np.log(np.sum(np.exp(logits - m), axis=1)))
        return pred, scores
    if score_method == "max_prob":
        probs = model.predict_proba(X)
        pred = model.classes_[np.argmax(probs, axis=1)]
        scores = 1.0 - np.max(probs, axis=1)
        return pred, scores
    raise ValueError(f"Unsupported score_method: {score_method!r}")


def evaluate_normal(model, X_test, y_test, classes):
    y_pred = model.predict(X_test)
    labels = list(range(len(classes)))

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        classes[i]: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i in labels
    }

    benign_mask = y_test == 0
    attack_mask = ~benign_mask
    benign_fpr = float(np.mean(y_pred[benign_mask] != 0)) if np.any(benign_mask) else 0.0
    attack_dr = float(np.mean(y_pred[attack_mask] != 0)) if np.any(attack_mask) else 0.0

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "benign_false_positive_rate": benign_fpr,
        "attack_detection_rate": attack_dr,
    }, cm


def evaluate_zeroday(
    model,
    X_val,
    y_val,
    X_test,
    y_test,
    classes,
    holdout_name: str,
    score_method: str = "max_prob",
):
    holdout_id = classes.index(holdout_name)
    is_unseen = y_test == holdout_id
    is_known = ~is_unseen

    y_val_pred, val_scores = _predict_and_score(model, X_val, score_method=score_method)
    threshold, thr_warning = select_threshold_youden(y_val, y_val_pred, val_scores)

    test_pred, test_scores = _predict_and_score(model, X_test, score_method=score_method)
    flagged = test_scores > threshold

    auroc = float(roc_auc_score(is_unseen.astype(np.int64), test_scores))
    detection_rate = float(np.mean(flagged[is_unseen])) if np.any(is_unseen) else 0.0
    false_alarm_rate = float(np.mean(flagged[is_known])) if np.any(is_known) else 0.0

    dest = {}
    unseen_preds = test_pred[is_unseen]
    unseen_flags = flagged[is_unseen]
    n_unseen = int(np.sum(is_unseen))
    dest["SUSPICIOUS"] = int(np.sum(unseen_flags))
    for gid in np.unique(unseen_preds[~unseen_flags]):
        dest[classes[int(gid)]] = int(np.sum(unseen_preds[~unseen_flags] == gid))
    dest_pct = {k: round(v / n_unseen, 4) for k, v in dest.items()} if n_unseen > 0 else {}

    known_macro_f1 = float(
        f1_score(y_test[is_known], test_pred[is_known], average="macro", zero_division=0)
    )

    y_open_true = np.where(is_unseen, -1, y_test)
    y_open_pred = np.where(flagged, -1, test_pred)
    open_set_macro_f1 = float(
        f1_score(y_open_true, y_open_pred, average="macro", zero_division=0)
    )
    open_labels = [*range(len(classes)), -1]
    cm_open = confusion_matrix(y_open_true, y_open_pred, labels=open_labels)

    metrics = {
        "auroc": auroc,
        "detection_rate": detection_rate,
        "false_alarm_rate": false_alarm_rate,
        "destination_breakdown": dest,
        "destination_breakdown_pct": dest_pct,
        "open_set_macro_f1": open_set_macro_f1,
        "known_macro_f1": known_macro_f1,
    }
    if thr_warning:
        metrics["threshold_warning"] = thr_warning

    return metrics, threshold, cm_open


def save_confusion_matrix_csv(cm: np.ndarray, classes: list[str], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + classes)
        for name, row in zip(classes, cm):
            writer.writerow([name] + row.tolist())


def save_loss_plot(history: dict, title: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted Cross-Entropy + L2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()