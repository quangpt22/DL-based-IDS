
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score
)

from models.ae_perclass.threshold import apply_threshold


BASE_DIR = Path(__file__).resolve().parent

SUSPICIOUS_ID = -1


# ==========================================
# 1. NORMAL CLASSIFICATION METRICS
# ==========================================

def evaluate_normal(
    y_true,
    predictions,
    classes,
    classes_
):

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    classes_ = np.asarray(classes_)

    benign_id = list(classes).index("BENIGN")

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        labels=classes_,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        predictions,
        labels=classes_,
        average="weighted",
        zero_division=0
    )

    # Class-level metrics

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            labels=classes_,
            zero_division=0
        )
    )

    per_class = {}
    accuracy_per_class = {}

    for i, class_id in enumerate(classes_):

        class_name = classes[int(class_id)]

        class_mask = y_true == class_id

        class_accuracy = (
            float(
                np.mean(
                    predictions[class_mask] == class_id
                )
            )
            if np.any(class_mask)
            else None
        )

        per_class[class_name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "accuracy": class_accuracy
        }

        accuracy_per_class[class_name] = class_accuracy

    # Binary IDS metrics

    benign_mask = y_true == benign_id
    attack_mask = y_true != benign_id

    benign_fpr = (
        float(
            np.mean(
                predictions[benign_mask] != benign_id
            )
        )
        if np.any(benign_mask)
        else None
    )

    attack_detection_rate = (
        float(
            np.mean(
                predictions[attack_mask] != benign_id
            )
        )
        if np.any(attack_mask)
        else None
    )

    # Confusion matrix

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=classes_
    )

    labels = [
        classes[int(c)] for c in classes_
    ]

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "accuracy_per_class": accuracy_per_class,
        "benign_false_positive_rate": benign_fpr,
        "attack_detection_rate": attack_detection_rate,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels
    }


# ==========================================
# 2. ZERO-DAY DETECTION METRICS
# ==========================================

def evaluate_zeroday(
    y_true,
    predictions,
    suspicious_scores,
    threshold,
    holdout_id,
    classes,
    classes_
):

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)

    scores = np.asarray(
        suspicious_scores,
        dtype=np.float64
    )

    classes_ = np.asarray(classes_)

    if holdout_id in classes_:
        raise ValueError(
            "Held-out class appears in known classes."
        )

    if np.any(~np.isin(predictions, classes_)):
        raise ValueError(
            "Invalid global class predictions."
        )

    # Held-out class = positive
    # Remaining known classes = negative

    unseen_mask = y_true == holdout_id
    known_mask = ~unseen_mask

    if not np.any(unseen_mask):
        raise ValueError(
            "No held-out samples in evaluation data."
        )

    if not np.any(known_mask):
        raise ValueError(
            "No known-class samples in evaluation data."
        )

    binary_true = unseen_mask.astype(np.int64)

    # AUROC does not depend on threshold

    auroc = roc_auc_score(
        binary_true,
        scores
    )

    # Apply rejection threshold

    final_predictions, flagged = apply_threshold(
        predictions,
        scores,
        threshold,
        suspicious_id=SUSPICIOUS_ID
    )

    detection_rate = np.mean(
        flagged[unseen_mask]
    )

    false_alarm_rate = np.mean(
        flagged[known_mask]
    )

    # Held-out destination breakdown

    destination_breakdown = {
        classes[int(c)]: int(
            np.sum(
                final_predictions[unseen_mask] == c
            )
        )
        for c in classes_
    }

    destination_breakdown["SUSPICIOUS"] = int(
        np.sum(
            final_predictions[unseen_mask]
            == SUSPICIOUS_ID
        )
    )

    total_unseen = int(np.sum(unseen_mask))

    destination_percentages = {
        name: count / total_unseen
        for name, count
        in destination_breakdown.items()
    }

    # Open-set classification

    open_set_true = y_true.copy()

    open_set_true[unseen_mask] = SUSPICIOUS_ID

    open_set_labels = list(
        classes_.astype(int)
    ) + [SUSPICIOUS_ID]

    open_set_macro_f1 = f1_score(
        open_set_true,
        final_predictions,
        labels=open_set_labels,
        average="macro",
        zero_division=0
    )

    # Known-class F1 WITHOUT rejection

    known_macro_f1 = f1_score(
        y_true[known_mask],
        predictions[known_mask],
        labels=classes_,
        average="macro",
        zero_division=0
    )

    # Per-class accuracy on known test flows
    # using raw predictions without rejection

    accuracy_per_class = {}

    for class_id in classes_:

        class_mask = y_true == class_id

        class_name = classes[int(class_id)]

        accuracy_per_class[class_name] = (
            float(
                np.mean(
                    predictions[class_mask] == class_id
                )
            )
            if np.any(class_mask)
            else None
        )

    # Open-set confusion matrix

    cm = confusion_matrix(
        open_set_true,
        final_predictions,
        labels=open_set_labels
    )

    labels = [
        classes[int(c)] for c in classes_
    ] + ["SUSPICIOUS"]

    return {
        "holdout_class": classes[int(holdout_id)],
        "auroc": float(auroc),
        "detection_rate": float(detection_rate),
        "false_alarm_rate": float(false_alarm_rate),
        "destination_breakdown": destination_breakdown,
        "destination_percentages": destination_percentages,
        "open_set_macro_f1": float(open_set_macro_f1),
        "known_macro_f1": float(known_macro_f1),
        "accuracy_per_class": accuracy_per_class,
        "n_unseen": total_unseen,
        "n_known": int(np.sum(known_mask)),
        "n_unseen_detected": int(
            np.sum(flagged[unseen_mask])
        ),
        "n_false_alarms": int(
            np.sum(flagged[known_mask])
        ),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels
    }


# ==========================================
# 3. SAVE CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(
    matrix,
    labels,
    directory,
    seed
):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    matrix = np.asarray(matrix)

    # Save CSV

    df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    df.index.name = "Actual / Predicted"

    df.to_csv(
        directory / f"seed{seed}_confusion_matrix.csv"
    )

    # Save PNG

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_xticks(
        np.arange(len(labels))
    )

    ax.set_yticks(
        np.arange(len(labels))
    )

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion Matrix")

    max_value = matrix.max()

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            value = int(matrix[i, j])

            color = (
                "white"
                if value > max_value / 2
                else "black"
            )

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=8
            )

    fig.tight_layout()

    fig.savefig(
        directory / f"seed{seed}_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 4. SAVE EXPERIMENT RESULTS
# ==========================================

def save_results(
    metrics,
    dataset_name,
    seed
):

    directory = (
        BASE_DIR
        / "results"
        / dataset_name
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    result_path = directory / f"seed{seed}.json"

    with open(
        result_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    save_confusion_matrix(
        metrics["confusion_matrix"],
        metrics["confusion_matrix_labels"],
        directory,
        seed
    )

    # Additional per-class accuracy table

    if "accuracy_per_class" in metrics:

        accuracy_df = pd.DataFrame(
            list(
                metrics["accuracy_per_class"].items()
            ),
            columns=["class", "accuracy"]
        )

        accuracy_df.to_csv(
            directory / f"seed{seed}_class_accuracy.csv",
            index=False
        )

    print("Results saved:", result_path)


# ==========================================
# 5. FINAL EVALUATION PIPELINE
# ==========================================

def evaluate_run(
    classifier,
    d,
    dataset_name,
    seed,
    config,
    train_seconds,
    threshold=None,
    holdout_id=None,
    threshold_info=None
):

    X_test = d["X_test"]
    y_test = d["y_test"]

    classes = d["classes"]

    start_time = time.perf_counter()

    predictions, suspicious_scores, scores = (
        classifier.predict_with_scores(X_test)
    )

    inference_seconds = (
        time.perf_counter() - start_time
    )

    # Normal classification: no rejection

    if holdout_id is None:

        metrics = evaluate_normal(
            y_true=y_test,
            predictions=predictions,
            classes=classes,
            classes_=classifier.classes_
        )

        mode = "normal"
        threshold = None

    # Zero-day classification

    else:

        if threshold is None:
            raise ValueError(
                "Zero-day mode requires a threshold."
            )

        metrics = evaluate_zeroday(
            y_true=y_test,
            predictions=predictions,
            suspicious_scores=suspicious_scores,
            threshold=threshold,
            holdout_id=holdout_id,
            classes=classes,
            classes_=classifier.classes_
        )

        mode = "zeroday"

    # Common project metadata

    metrics.update({
        "model": "ae_perclass",
        "dataset": dataset_name,
        "mode": mode,
        "seed": int(seed),
        "threshold": (
            float(threshold)
            if threshold is not None
            else None
        ),
        "threshold_info": threshold_info,
        "train_seconds": float(train_seconds),
        "inference_seconds": float(inference_seconds),
        "inference_ms_per_flow": (
            float(inference_seconds * 1000 / len(X_test))
            if len(X_test) > 0
            else None
        ),
        "n_test": int(len(X_test)),
        "n_features": int(X_test.shape[1]),
        "n_known_classes": int(
            len(classifier.classes_)
        ),
        "known_classes": (
            classifier.classes_.tolist()
        ),
        "config": config
    })

    save_results(
        metrics,
        dataset_name,
        seed
    )

    return metrics
