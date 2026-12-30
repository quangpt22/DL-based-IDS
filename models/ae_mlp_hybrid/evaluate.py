# models/ae_mlp_hybrid/evaluate.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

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
        raise ValueError(
            f"predict_components dict missing prediction key; keys={list(comp.keys())}"
        )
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


def _binary_detection_metrics(
    y_true_binary: np.ndarray,
    y_pred_binary: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, float]:
    auroc = (
        float(roc_auc_score(y_true_binary, scores))
        if len(np.unique(y_true_binary)) > 1
        else float("nan")
    )
    attacks = y_true_binary == 1
    benign = y_true_binary == 0
    det_rate = float(np.mean(y_pred_binary[attacks] == 1)) if np.any(attacks) else float("nan")
    far = float(np.mean(y_pred_binary[benign] == 1)) if np.any(benign) else float("nan")
    open_set_macro_f1 = float(
        f1_score(y_true_binary, y_pred_binary, average="macro", zero_division=0)
    )
    return {
        "auroc": auroc,
        "detection_rate": det_rate,
        "false_alarm_rate": far,
        "open_set_macro_f1": open_set_macro_f1,
    }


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

    mlp_macro_f1 = float(f1_score(y_test, mlp_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, hybrid_pred, average="macro", zero_division=0))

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
        "macro_f1": macro_f1,
        "macro_f1_unflagged": macro_f1_unflagged,
        "rejection_rate": rejection_rate,
        "mlp_standalone": {"macro_f1": mlp_macro_f1},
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

    keep_bin = (y_test == 0) | (y_test == holdout_id)
    y_bin = (y_test[keep_bin] == holdout_id).astype(int)

    mlp_threshold = getattr(model, "mlp_threshold", 0.5)
    ae_threshold = getattr(model, "ae_threshold", float(np.median(ae_score)))

    mlp_bin_pred = (mlp_score[keep_bin] > mlp_threshold).astype(int)
    ae_bin_pred = (ae_score[keep_bin] > ae_threshold).astype(int)
    hybrid_bin_pred = (hybrid_pred[keep_bin] == SUSPICIOUS_LABEL).astype(int)

    ablation = {
        "mlp_only": _binary_detection_metrics(y_bin, mlp_bin_pred, mlp_score[keep_bin]),
        "ae_only": _binary_detection_metrics(y_bin, ae_bin_pred, ae_score[keep_bin]),
        "hybrid": _binary_detection_metrics(y_bin, hybrid_bin_pred, hybrid_score[keep_bin]),
    }

    if seed == 0:
        val_ae_err = model.ae_reconstruction_error(X_val)
        test_ae_err = model.ae_reconstruction_error(X_test)
        _save_ae_distribution_plot(
            benign_val_err=val_ae_err[y_val == 0],
            known_attack_val_err=val_ae_err[y_val != 0],
            heldout_test_err=test_ae_err[y_test == holdout_id],
            threshold=float(ae_threshold),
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
    }
    with open(out_dir / f"seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics