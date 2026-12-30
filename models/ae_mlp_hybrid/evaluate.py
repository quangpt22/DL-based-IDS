# models/ae_mlp_hybrid/evaluate.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from models.ae_mlp_hybrid.model import HybridIDS

SUSPICIOUS_LABEL = -1


def _pick_key(
    comp: Dict[str, np.ndarray],
    candidates: Tuple[str, ...],
) -> Optional[np.ndarray]:
    for key in candidates:
        if key in comp and comp[key] is not None:
            return np.asarray(comp[key])
    return None


def _unpack_predictions(
    model: HybridIDS,
    X: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    raw = model.predict_components(X)
    if isinstance(raw, dict):
        comp = {k: np.asarray(v) for k, v in raw.items()}
        for key in ("hybrid_pred", "pred", "y_pred"):
            if key in comp:
                return comp[key], comp
        raise ValueError(f"predict_components dict missing prediction key; keys={list(comp.keys())}")
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return np.asarray(raw[0]), {k: np.asarray(v) for k, v in raw[1].items()}
    if isinstance(raw, tuple) and len(raw) == 7:
        hybrid_pred, mlp_pred, mlp_score, ae_score, norm_mlp, norm_ae, hybrid_score = raw
        return np.asarray(hybrid_pred), {
            "mlp_pred": np.asarray(mlp_pred),
            "mlp_score": np.asarray(mlp_score),
            "ae_score": np.asarray(ae_score),
            "norm_mlp": np.asarray(norm_mlp),
            "norm_ae": np.asarray(norm_ae),
            "hybrid_score": np.asarray(hybrid_score),
        }
    raise ValueError(f"Unexpected predict_components return value: {type(raw)}")


def _save_confusion_matrix_csv(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    out_path: Path,
) -> None:
    labels = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    names = [
        "SUSPICIOUS"
        if int(lbl) == SUSPICIOUS_LABEL
        else (classes[int(lbl)] if 0 <= int(lbl) < len(classes) else str(lbl))
        for lbl in labels
    ]
    pd.DataFrame(cm, index=names, columns=names).to_csv(out_path)


def _save_ae_distribution_plot(
    benign_val_err: np.ndarray,
    known_attack_val_err: np.ndarray,
    heldout_test_err: np.ndarray,
    threshold: float,
    title: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(8, 4.5))
    bins = 50
    if benign_val_err.size > 0:
        plt.hist(benign_val_err, bins=bins, density=True, alpha=0.55, label="BENIGN (val)")
    if known_attack_val_err.size > 0:
        plt.hist(known_attack_val_err, bins=bins, density=True, alpha=0.55, label="Known attack (val)")
    if heldout_test_err.size > 0:
        plt.hist(heldout_test_err, bins=bins, density=True, alpha=0.55, label="Held-out attack (test)")
    plt.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label="AE threshold")
    plt.xscale("log")
    plt.xlabel("AE Reconstruction Error (MSE)")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    benign_id: int = 0,
) -> Dict[str, Any]:
    labels = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    names = [
        "SUSPICIOUS"
        if int(lbl) == SUSPICIOUS_LABEL
        else (classes[int(lbl)] if 0 <= int(lbl) < len(classes) else str(lbl))
        for lbl in labels
    ]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }
        for name, p, r, f, s in zip(names, prec, rec, f1, sup)
    }

    benign_mask = y_true == benign_id
    benign_fpr = float(np.mean(y_pred[benign_mask] != benign_id)) if np.any(benign_mask) else float("nan")
    attack_mask = y_true != benign_id
    attack_detection_rate = (
        float(np.mean(y_pred[attack_mask] != benign_id)) if np.any(attack_mask) else float("nan")
    )

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "benign_fpr": benign_fpr,
        "attack_detection_rate": attack_detection_rate,
        "per_class": per_class,
    }


def _zeroday_all_flows_metrics(
    y_true: np.ndarray,
    holdout_id: int,
    hybrid_pred: np.ndarray,
    pred_bin_variant: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, float]:
    # Held-out vs. ALL remaining flows (BENIGN + known attacks)
    y_bin = (y_true == holdout_id).astype(int)
    auroc = float(roc_auc_score(y_bin, scores)) if len(np.unique(y_bin)) > 1 else float("nan")

    non_holdout = y_true != holdout_id
    det_rate = float(np.mean(pred_bin_variant[y_bin == 1] == 1)) if np.any(y_bin == 1) else float("nan")
    far = float(np.mean(pred_bin_variant[non_holdout] == 1)) if np.any(non_holdout) else float("nan")

    # Open-set macro-F1 across all known classes + SUSPICIOUS (-1)
    open_labels = sorted(set(np.unique(y_true).tolist()) | set(np.unique(hybrid_pred).tolist()))
    open_set_macro_f1 = float(
        f1_score(y_true, hybrid_pred, labels=open_labels, average="macro", zero_division=0)
    )

    return {
        "auroc": auroc,
        "detection_rate": det_rate,
        "false_alarm_rate": far,
        "open_set_macro_f1": open_set_macro_f1,
    }


def _destination_breakdown(
    y_true: np.ndarray,
    holdout_id: int,
    hybrid_pred: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    mask = y_true == holdout_id
    dest = hybrid_pred[mask]
    total = int(dest.size)
    counts: Dict[str, int] = {}
    for val in sorted(np.unique(dest).tolist()):
        label = (
            "SUSPICIOUS"
            if int(val) == SUSPICIOUS_LABEL
            else (classes[int(val)] if 0 <= int(val) < len(classes) else str(val))
        )
        counts[label] = int(np.sum(dest == val))
    rates = {k: (v / total if total else float("nan")) for k, v in counts.items()}
    return {"total_heldout": total, "counts": counts, "rates": rates}


def evaluate_normal(
    model: HybridIDS,
    d: Dict[str, Any],
    seed: int,
    train_seconds: float,
    out_dir: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_test = d["X_test"]
    y_test = d["y_test"]
    classes = list(d["classes"])

    hybrid_pred, comp = _unpack_predictions(model, X_test)
    mlp_pred = _pick_key(comp, ("mlp_pred", "pred_mlp", "mlp_preds"))
    if mlp_pred is None:
        raise KeyError(f"Missing mlp_pred in comp; keys={list(comp.keys())}")

    mlp_summary = _multiclass_metrics(y_test, mlp_pred, classes)
    hybrid_summary = _multiclass_metrics(y_test, hybrid_pred, classes)

    keep = hybrid_pred != SUSPICIOUS_LABEL
    macro_f1_unflagged = (
        float(f1_score(y_test[keep], hybrid_pred[keep], average="macro", zero_division=0))
        if np.any(keep)
        else float("nan")
    )
    rejection_rate = float(np.mean(hybrid_pred == SUSPICIOUS_LABEL))

    _save_confusion_matrix_csv(
        y_true=y_test,
        y_pred=hybrid_pred,
        classes=classes,
        out_path=out_dir / f"seed{seed}_cm.csv",
    )

    metrics = {
        "dataset": "normal",
        "seed": seed,
        "train_seconds": float(train_seconds),
        "accuracy": hybrid_summary["accuracy"],
        "macro_f1": hybrid_summary["macro_f1"],
        "weighted_f1": hybrid_summary["weighted_f1"],
        "benign_fpr": hybrid_summary["benign_fpr"],
        "attack_detection_rate": hybrid_summary["attack_detection_rate"],
        "per_class": hybrid_summary["per_class"],
        "macro_f1_unflagged": macro_f1_unflagged,
        "rejection_rate": rejection_rate,
        "mlp_standalone": mlp_summary,
        "thresholds": {
            "mlp_threshold": getattr(model, "mlp_threshold", None),
            "ae_threshold": getattr(model, "ae_threshold", None),
        },
        "config": getattr(model, "config", {}),
    }
    with open(out_dir / f"seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def evaluate_zeroday(
    model: HybridIDS,
    d: Dict[str, Any],
    dataset_name: str,
    seed: int,
    train_seconds: float,
    out_dir: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_val = d["X_val"]
    y_val = d["y_val"]
    X_test = d["X_test"]
    y_test = d["y_test"]
    classes = list(d["classes"])

    holdout_name = dataset_name.replace("zeroday_", "", 1).replace("_", " ")
    holdout_id = classes.index(holdout_name)

    hybrid_pred, comp = _unpack_predictions(model, X_test)
    mlp_pred = _pick_key(comp, ("mlp_pred", "pred_mlp", "mlp_preds"))
    if mlp_pred is None:
        raise KeyError(f"Missing mlp_pred in comp; keys={list(comp.keys())}")

    mlp_score = _pick_key(comp, ("mlp_score", "mlp_conf", "mlp_max_prob", "mlp_prob"))
    if mlp_score is None:
        mlp_score = (mlp_pred != 0).astype(np.float32)

    ae_score = _pick_key(
        comp,
        ("ae_score", "ae_err", "ae_error", "recon_err", "ae_norm_score", "ae_mse"),
    )
    if ae_score is None:
        ae_score = np.asarray(model.ae_reconstruction_error(X_test))

    hybrid_score = _pick_key(
        comp,
        ("hybrid_score", "score", "anomaly_score", "suspicious_score"),
    )
    if hybrid_score is None:
        hybrid_score = ae_score

    _save_confusion_matrix_csv(
        y_true=y_test,
        y_pred=hybrid_pred,
        classes=classes,
        out_path=out_dir / f"seed{seed}_cm.csv",
    )

    known_mask = y_test != holdout_id
    known_macro_f1 = (
        float(f1_score(y_test[known_mask], mlp_pred[known_mask], average="macro", zero_division=0))
        if np.any(known_mask)
        else float("nan")
    )

    mlp_threshold = float(getattr(model, "mlp_threshold", 0.5))
    ae_threshold = float(getattr(model, "ae_threshold", float(np.median(ae_score))))

    mlp_bin_pred = (mlp_score > mlp_threshold).astype(int)
    ae_bin_pred = (ae_score > ae_threshold).astype(int)
    hybrid_bin_pred = (hybrid_pred == SUSPICIOUS_LABEL).astype(int)

    ablation = {
        "mlp_only": _zeroday_all_flows_metrics(y_test, holdout_id, hybrid_pred, mlp_bin_pred, mlp_score),
        "ae_only": _zeroday_all_flows_metrics(y_test, holdout_id, hybrid_pred, ae_bin_pred, ae_score),
        "hybrid": _zeroday_all_flows_metrics(y_test, holdout_id, hybrid_pred, hybrid_bin_pred, hybrid_score),
    }

    destination_breakdown = _destination_breakdown(y_test, holdout_id, hybrid_pred, classes)

    if seed == 0:
        val_ae_err = model.ae_reconstruction_error(X_val)
        test_ae_err = model.ae_reconstruction_error(X_test)
        _save_ae_distribution_plot(
            benign_val_err=val_ae_err[y_val == 0],
            known_attack_val_err=val_ae_err[y_val != 0],
            heldout_test_err=test_ae_err[y_test == holdout_id],
            threshold=ae_threshold,
            title=f"AE Reconstruction Error - {dataset_name}",
            out_path=out_dir / "ae_dist_seed0.png",
        )

    metrics = {
        "dataset": dataset_name,
        "holdout": holdout_name,
        "seed": seed,
        "train_seconds": float(train_seconds),
        "known_macro_f1": known_macro_f1,
        "ablation": ablation,
        "destination_breakdown": destination_breakdown,
        "thresholds": {
            "mlp_threshold": mlp_threshold,
            "ae_threshold": ae_threshold,
        },
        "config": getattr(model, "config", {}),
    }
    with open(out_dir / f"seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics