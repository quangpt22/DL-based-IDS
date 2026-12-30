from __future__ import annotations

import copy
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from data.data import load_split
from models.ae_mlp_hybrid.evaluate import evaluate_normal, evaluate_zeroday
from models.ae_mlp_hybrid.train import parse_dataset_arg, train_one, tune_on_val

ROOT = Path("models/ae_mlp_hybrid")
CONFIG_PATH = ROOT / "config.yaml"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "artifacts"


def _mean_std_cols(prefix: str, vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {f"{prefix}_mean": float("nan"), f"{prefix}_std": float("nan")}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {f"{prefix}_mean": mean, f"{prefix}_std": std}


def apply_dataset_overrides(base_cfg: Dict[str, Any], ds_name: str) -> Dict[str, Any]:
    """Deep-merge per-dataset overrides from config.yaml onto a copy of base_cfg."""
    cfg = copy.deepcopy(base_cfg)
    overrides = (cfg.get("dataset_overrides") or {}).get(ds_name, {})
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(cfg.get(section), dict):
            cfg[section].update(values)
        else:
            cfg[section] = values
    return cfg


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    run_start = time.perf_counter()
    print(f"[{_ts()}] Starting ae_mlp_hybrid run_all", flush=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        base_cfg: Dict[str, Any] = yaml.safe_load(f)

    seeds: List[int] = list(base_cfg.get("seeds", [0, 1, 2]))
    datasets: List[str] = list(base_cfg.get("datasets", []))
    summary_rows: List[Dict[str, Any]] = []

    for ds_name in datasets:
        ds_start = time.perf_counter()
        print(f"[{_ts()}] [{ds_name}] Loading split & tuning on val...", flush=True)

        mode, holdout = parse_dataset_arg(ds_name)
        d = load_split(mode) if holdout is None else load_split(mode, holdout)

        ds_overrides = copy.deepcopy((base_cfg.get("dataset_overrides") or {}).get(ds_name, {}))
        ds_cfg = apply_dataset_overrides(base_cfg, ds_name)

        tune_t0 = time.perf_counter()
        tuned_cfg = tune_on_val(
            base_config=ds_cfg,
            X_train=d["X_train"],
            y_train=d["y_train"],
            X_val=d["X_val"],
            y_val=d["y_val"],
            w_multi=d["w_multi"],
            seed=seeds[0],
            locked_overrides=ds_overrides,
        )
        print(
            f"[{_ts()}] [{ds_name}] Tuning finished in {time.perf_counter() - tune_t0:.2f}s",
            flush=True,
        )

        ds_out = RESULTS_DIR / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)
        with open(ds_out / "best_config.json", "w", encoding="utf-8") as f:
            json.dump(
                {"mlp": tuned_cfg.get("mlp", {}), "ae": tuned_cfg.get("ae", {})},
                f,
                indent=2,
            )

        run_metrics = []
        for seed in seeds:
            seed_t0 = time.perf_counter()
            print(f"[{_ts()}] [{ds_name}] Training seed {seed}...", flush=True)
            model, d_seed, train_sec = train_one(ds_name, tuned_cfg, seed, ARTIFACTS_DIR)
            if ds_name == "normal":
                m = evaluate_normal(model, d_seed, seed, train_sec, ds_out)
            else:
                m = evaluate_zeroday(model, d_seed, ds_name, seed, train_sec, ds_out)
            run_metrics.append(m)
            print(
                f"[{_ts()}] [{ds_name}] Seed {seed} done "
                f"(train={train_sec:.2f}s, total_seed={time.perf_counter() - seed_t0:.2f}s) -> {ds_out}",
                flush=True,
            )

        print(
            f"[{_ts()}] [{ds_name}] Folder complete in {time.perf_counter() - ds_start:.2f}s -> {ds_out}",
            flush=True,
        )

        if ds_name == "normal":
            row: Dict[str, Any] = {"dataset": ds_name, "variant": "hybrid"}
            row.update(_mean_std_cols("accuracy", [m["accuracy"] for m in run_metrics]))
            row.update(_mean_std_cols("macro_f1", [m["macro_f1"] for m in run_metrics]))
            row.update(_mean_std_cols("weighted_f1", [m["weighted_f1"] for m in run_metrics]))
            row.update(_mean_std_cols("benign_fpr", [m["benign_fpr"] for m in run_metrics]))
            row.update(
                _mean_std_cols(
                    "attack_detection_rate",
                    [m["attack_detection_rate"] for m in run_metrics],
                )
            )
            row.update(_mean_std_cols("macro_f1_unflagged", [m["macro_f1_unflagged"] for m in run_metrics]))
            row.update(_mean_std_cols("rejection_rate", [m["rejection_rate"] for m in run_metrics]))
            row.update(
                _mean_std_cols(
                    "mlp_standalone_macro_f1",
                    [m["mlp_standalone"]["macro_f1"] for m in run_metrics],
                )
            )
            row.update(_mean_std_cols("train_seconds", [m["train_seconds"] for m in run_metrics]))
            summary_rows.append(row)
        else:
            for variant in ("mlp_only", "ae_only", "hybrid"):
                row = {"dataset": ds_name, "variant": variant}
                row.update(_mean_std_cols("auroc", [m["ablation"][variant]["auroc"] for m in run_metrics]))
                row.update(
                    _mean_std_cols(
                        "detection_rate",
                        [m["ablation"][variant]["detection_rate"] for m in run_metrics],
                    )
                )
                row.update(
                    _mean_std_cols(
                        "false_alarm_rate",
                        [m["ablation"][variant]["false_alarm_rate"] for m in run_metrics],
                    )
                )
                row.update(
                    _mean_std_cols(
                        "open_set_macro_f1",
                        [m["ablation"][variant]["open_set_macro_f1"] for m in run_metrics],
                    )
                )
                row.update(_mean_std_cols("known_macro_f1", [m["known_macro_f1"] for m in run_metrics]))
                row.update(_mean_std_cols("train_seconds", [m["train_seconds"] for m in run_metrics]))
                summary_rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(
        f"[{_ts()}] Saved summary to {summary_path} (total={time.perf_counter() - run_start:.2f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()