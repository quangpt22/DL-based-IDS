from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from data.data import load_split
from models.ae_mlp_hybrid.model import HybridIDS


def parse_dataset_arg(dataset_name: str) -> Tuple[str, str | None]:
    if dataset_name == "normal":
        return "normal", None
    if dataset_name.startswith("zeroday_"):
        attack_raw = dataset_name[len("zeroday_") :]
        return "zeroday", attack_raw.replace("_", " ")
    raise ValueError(f"Unknown dataset name: {dataset_name}")


def _apply_locked_overrides(
    cfg: Dict[str, Any],
    overrides: Dict[str, Any],
) -> None:
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(cfg.get(section), dict):
            cfg[section].update(values)
        else:
            cfg[section] = values


def tune_on_val(
    base_config: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_multi: np.ndarray,
    seed: int = 0,
    locked_overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Small validation-only grid search (no test access), locking dataset_overrides."""
    locked = copy.deepcopy(locked_overrides or {})
    locked_mlp = locked.get("mlp", {}) if isinstance(locked.get("mlp"), dict) else {}
    locked_ae = locked.get("ae", {}) if isinstance(locked.get("ae"), dict) else {}

    tune_cfg = base_config.get("tuning", {})
    if not tune_cfg.get("enabled", False):
        cfg = copy.deepcopy(base_config)
        _apply_locked_overrides(cfg, locked)
        return cfg

    best_cfg = copy.deepcopy(base_config)
    _apply_locked_overrides(best_cfg, locked)
    best_score = -1.0

    mlp_grids = list(tune_cfg.get("mlp_hidden_dims", [base_config["mlp"]["hidden_dims"]]))
    if "hidden_dims" in locked_mlp:
        mlp_grids = [locked_mlp["hidden_dims"]]

    ae_latents = list(tune_cfg.get("ae_latent_dims", [base_config["ae"]["latent_dim"]]))
    if "latent_dim" in locked_ae:
        ae_latents = [locked_ae["latent_dim"]]

    epochs = int(tune_cfg.get("epochs", tune_cfg.get("max_epochs", 30)))
    patience = int(tune_cfg.get("patience", 5))

    for h_dims in mlp_grids:
        for lat in ae_latents:
            cfg = copy.deepcopy(base_config)
            cfg["mlp"]["hidden_dims"] = h_dims
            cfg["mlp"]["epochs"] = epochs
            cfg["mlp"]["max_epochs"] = epochs
            cfg["mlp"]["patience"] = patience
            cfg["ae"]["latent_dim"] = lat
            cfg["ae"]["epochs"] = epochs
            cfg["ae"]["max_epochs"] = epochs
            cfg["ae"]["patience"] = patience
            _apply_locked_overrides(cfg, locked)

            model = HybridIDS(config=cfg, seed=seed)
            model.fit(X_train, y_train, X_val, y_val, class_weight=w_multi)
            comp = model.predict_components(X_val)

            mlp_f1 = f1_score(y_val, comp["mlp_pred"], average="macro", zero_division=0)
            is_attack_val = (y_val != 0).astype(np.int64)
            ae_auc = (
                roc_auc_score(is_attack_val, comp["ae_error"])
                if len(np.unique(is_attack_val)) > 1
                else 0.5
            )
            combined = 0.5 * mlp_f1 + 0.5 * ae_auc
            if combined > best_score:
                best_score = combined
                best_cfg = copy.deepcopy(cfg)

    # Restore full training epoch budgets after tuning while preserving locked overrides
    best_cfg["mlp"]["epochs"] = base_config["mlp"].get(
        "epochs", base_config["mlp"].get("max_epochs", 100)
    )
    best_cfg["mlp"]["max_epochs"] = best_cfg["mlp"]["epochs"]
    best_cfg["mlp"]["patience"] = base_config["mlp"].get("patience", 7)
    best_cfg["ae"]["epochs"] = base_config["ae"].get(
        "epochs", base_config["ae"].get("max_epochs", 100)
    )
    best_cfg["ae"]["max_epochs"] = best_cfg["ae"]["epochs"]
    best_cfg["ae"]["patience"] = base_config["ae"].get("patience", 8)
    _apply_locked_overrides(best_cfg, locked)
    return best_cfg


def train_one(
    dataset_name: str,
    config: Dict[str, Any],
    seed: int,
    artifacts_dir: str | Path,
) -> Tuple[HybridIDS, Dict[str, Any], float]:
    mode, holdout = parse_dataset_arg(dataset_name)
    d = load_split(mode) if holdout is None else load_split(mode, holdout)

    X_train, y_train = d["X_train"], d["y_train"]
    X_val, y_val = d["X_val"], d["y_val"]
    w_multi = d["w_multi"]

    t0 = time.perf_counter()
    model = HybridIDS(config=config, seed=seed)
    model.fit(X_train, y_train, X_val, y_val, class_weight=w_multi)
    train_seconds = float(time.perf_counter() - t0)

    out_dir = Path(artifacts_dir) / dataset_name / f"seed{seed}"
    model.save(out_dir)
    print(f"[train_one] {dataset_name} seed={seed} took {train_seconds:.2f}s -> {out_dir}", flush=True)
    return model, d, train_seconds