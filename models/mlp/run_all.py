import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
from itertools import product
import json
import random
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
import yaml

from data.data import load_split
from models.mlp.evaluate import (
    evaluate_normal,
    evaluate_zeroday,
    save_confusion_matrix_csv,
    save_loss_plot,
)
from models.mlp.model import MLPClassifier

DATASETS = [
    ("normal", None, "normal"),
    ("zeroday", "DDoS", "zeroday_DDoS"),
    ("zeroday", "PortScan", "zeroday_PortScan"),
    ("zeroday", "Web Attack", "zeroday_Web_Attack"),
    ("zeroday", "Bot", "zeroday_Bot"),
]

MODEL_META_KEYS = {"seeds", "tuning", "dataset_overrides", "score_method"}


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def build_dataset_cfg(base_cfg: dict, tag: str, best_configs: dict) -> dict:
    cfg = {k: v for k, v in base_cfg.items() if k not in MODEL_META_KEYS}
    overrides = (base_cfg.get("dataset_overrides") or {}).get(tag, {})
    tuned = {
        k: v
        for k, v in (best_configs.get(tag) or {}).items()
        if k != "val_macro_f1"
    }
    cfg.update(overrides)
    cfg.update(tuned)
    if "dtype" in cfg and not isinstance(cfg["dtype"], str):
        cfg["dtype"] = np.dtype(cfg["dtype"]).name
    return cfg


def main():
    root = Path(__file__).resolve().parent
    config_path = root / "config.yaml"
    base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seeds = base_cfg.get("seeds", [0, 1, 2])
    score_method = base_cfg.get("score_method", "max_prob")
    tuning_cfg = base_cfg.get("tuning") or {}

    results_root = root / "results"
    artifacts_root = root / "artifacts"
    results_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    best_configs_path = results_root / "best_configs.json"
    best_configs = (
        json.loads(best_configs_path.read_text(encoding="utf-8"))
        if best_configs_path.exists()
        else {}
    )
    tuning_trials = []
    summary_rows = []

    for mode, holdout_name, tag in DATASETS:
        print(f"\n=== Dataset: {tag} ===")
        d = (
            load_split("normal")
            if mode == "normal"
            else load_split("zeroday", holdout_name)
        )
        X_train, y_train = d["X_train"], d["y_train"]
        X_val, y_val = d["X_val"], d["y_val"]
        X_test, y_test = d["X_test"], d["y_test"]
        w_multi = d["w_multi"]
        classes = list(d["classes"])

        tune_seed = int(tuning_cfg.get("seed", 0))
        best_model = None
        best_model_seconds = None

        # Phase 1: Validation-only grid search (no test leakage)
        if tuning_cfg.get("enabled", False):
            grid = tuning_cfg.get("grid") or {}
            hidden_grid = grid.get("hidden_dims", [[128, 64], [256, 128]])
            lr_grid = grid.get("lr", [0.001, 0.0005])

            best_score = -1.0
            best_entry = None
            for hidden_dims, lr in product(hidden_grid, lr_grid):
                set_global_seed(tune_seed)
                t_cfg = build_dataset_cfg(base_cfg, tag, {})
                t_cfg.update(
                    {"seed": tune_seed, "hidden_dims": hidden_dims, "lr": lr}
                )

                t0 = time.perf_counter()
                t_model = MLPClassifier(t_cfg).fit(
                    X_train, y_train, X_val, y_val, class_weight=w_multi
                )
                val_pred = t_model.predict(X_val)
                val_macro_f1 = float(
                    f1_score(y_val, val_pred, average="macro", zero_division=0)
                )
                elapsed = float(time.perf_counter() - t0)

                tuning_trials.append({
                    "dataset": tag,
                    "seed": tune_seed,
                    "hidden_dims": json.dumps(hidden_dims),
                    "lr": lr,
                    "val_macro_f1": round(val_macro_f1, 4),
                    "seconds": round(elapsed, 2),
                })
                print(
                    f"  [tune seed={tune_seed}] hidden={hidden_dims} lr={lr} "
                    f"-> val_macro_f1={val_macro_f1:.4f} ({elapsed:.1f}s)"
                )

                if val_macro_f1 > best_score:
                    best_score = val_macro_f1
                    best_entry = {
                        "hidden_dims": hidden_dims,
                        "lr": lr,
                        "val_macro_f1": round(val_macro_f1, 4),
                    }
                    best_model = t_model
                    best_model_seconds = elapsed
            best_configs[tag] = best_entry

        # Phase 2: 3-seed evaluation with per-dataset tuned config
        seed_records = []
        for seed in seeds:
            set_global_seed(seed)
            cfg = build_dataset_cfg(base_cfg, tag, best_configs)
            cfg["seed"] = seed

            if seed == tune_seed and best_model is not None:
                model = best_model
                train_seconds = best_model_seconds
                reused_from_tune = True
            else:
                t0 = time.perf_counter()
                model = MLPClassifier(cfg).fit(
                    X_train, y_train, X_val, y_val, class_weight=w_multi
                )
                train_seconds = float(time.perf_counter() - t0)
                reused_from_tune = False

            model.save(artifacts_root / tag / f"seed{seed}")
            save_loss_plot(
                model.history_,
                f"MLP Loss — {tag} (seed {seed})",
                results_root / tag / f"loss_seed{seed}.png",
            )

            out = {
                "dataset": tag,
                "seed": seed,
                "train_seconds": round(train_seconds, 2),
                "reused_from_tune": reused_from_tune,
                "config": cfg,
            }

            if mode == "normal":
                metrics, cm = evaluate_normal(model, X_test, y_test, classes)
                out.update(metrics)
                out["threshold"] = None
                save_confusion_matrix_csv(
                    cm, classes, results_root / tag / f"cm_seed{seed}.csv"
                )
            else:
                metrics, threshold, cm_open = evaluate_zeroday(
                    model,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    classes,
                    holdout_name,
                    score_method,
                )
                out.update(metrics)
                out["threshold"] = threshold
                save_confusion_matrix_csv(
                    cm_open,
                    [*classes, "SUSPICIOUS"],
                    results_root / tag / f"cm_open_seed{seed}.csv",
                )

            out_path = results_root / tag / f"seed{seed}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            seed_records.append(out)
            note = " (reused from tune)" if reused_from_tune else ""
            print(f"  seed {seed} done in {train_seconds:.1f}s{note}")

        keys = (
            [
                "accuracy",
                "macro_f1",
                "weighted_f1",
                "benign_false_positive_rate",
                "attack_detection_rate",
                "train_seconds",
            ]
            if mode == "normal"
            else [
                "auroc",
                "detection_rate",
                "false_alarm_rate",
                "open_set_macro_f1",
                "known_macro_f1",
                "train_seconds",
            ]
        )
        row = {"dataset": tag}
        for k in keys:
            vals = np.array([r[k] for r in seed_records], dtype=np.float64)
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_std"] = (
                round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
            )
        summary_rows.append(row)

    # Save tuning evidence
    if tuning_trials:
        trials_path = results_root / "tuning_trials.csv"
        with trials_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset",
                    "seed",
                    "hidden_dims",
                    "lr",
                    "val_macro_f1",
                    "seconds",
                ],
            )
            writer.writeheader()
            writer.writerows(tuning_trials)
        best_configs_path.write_text(
            json.dumps(best_configs, indent=2), encoding="utf-8"
        )
        print(f"\nSaved tuning trials to {trials_path}")
        print(f"Saved best configs to {best_configs_path}")

    all_fields = ["dataset"]
    for r in summary_rows:
        for k in r:
            if k not in all_fields:
                all_fields.append(k)

    summary_path = results_root / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()