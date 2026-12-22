
import argparse
import json

from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from data.data import load_split

from models.ae_perclass.train import (
    load_config,
    train_perclass
)

from models.ae_perclass.classifier import (
    PerClassAutoencoder
)


BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 1. DATASET DEFINITIONS
# ==========================================

DATASETS = {
    "normal": None,
    "zeroday_DDoS": "DDoS",
    "zeroday_PortScan": "PortScan",
    "zeroday_Web_Attack": "Web Attack",
    "zeroday_Bot": "Bot"
}


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset(dataset_name):

    if dataset_name not in DATASETS:

        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    holdout = DATASETS[dataset_name]

    if holdout is None:

        d = load_split("normal")

        holdout_id = None

    else:

        d = load_split(
            "zeroday",
            holdout
        )

        holdout_id = d["classes"].index(
            holdout
        )

        # Prevent held-out class leakage

        assert holdout_id not in d["y_train"]
        assert holdout_id not in d["y_val"]

    return d, holdout_id


# ==========================================
# 3. GENERATE HYPERPARAMETER GRID
# ==========================================

def generate_grid(config):

    tuning_config = config["tuning"]

    latent_dims = tuning_config["latent_dims"]

    learning_rates = (
        tuning_config["learning_rates"]
    )

    candidates = []

    for latent_dim, learning_rate in product(
        latent_dims,
        learning_rates
    ):

        candidate = deepcopy(config)

        candidate["model"]["latent_dim"] = (
            latent_dim
        )

        candidate["training"]["learning_rate"] = (
            learning_rate
        )

        candidates.append(candidate)

    return candidates


# ==========================================
# 4. TUNE ONE DATASET
# ==========================================

def tune_dataset(dataset_name, config):

    d, holdout_id = load_dataset(
        dataset_name
    )

    seed = config["tuning"]["seed"]

    candidates = generate_grid(config)

    known_classes = np.unique(
        d["y_train"]
    )

    records = []

    print("\n" + "=" * 60)
    print("TUNING DATASET:", dataset_name)
    print("Number of candidates:", len(candidates))
    print("Known classes:", known_classes)
    print("=" * 60)

    for index, candidate in enumerate(
        candidates,
        start=1
    ):

        latent_dim = (
            candidate["model"]["latent_dim"]
        )

        learning_rate = (
            candidate["training"]["learning_rate"]
        )

        candidate_name = (
            f"candidate_{index}"
        )

        artifact_name = (
            f"tuning/{dataset_name}/{candidate_name}"
        )

        print("\n" + "-" * 60)

        print(
            f"Candidate {index}/{len(candidates)}"
        )

        print("Latent dimension:", latent_dim)
        print("Learning rate:", learning_rate)

        # ==================================
        # TRAIN AUTOENCODERS
        # ==================================

        _, _, _, training_times = (
            train_perclass(
                d=d,
                config=candidate,
                dataset_name=artifact_name,
                seed=seed
            )
        )

        directory = (
            BASE_DIR
            / "artifacts"
            / artifact_name
            / f"seed{seed}"
        )

        classifier = PerClassAutoencoder.load(
            directory
        )

        assert np.array_equal(
            classifier.classes_,
            known_classes
        )

        if holdout_id is not None:

            assert (
                holdout_id
                not in classifier.classes_
            )

        # ==================================
        # FIT NORMALIZATION
        # ==================================

        classifier.fit_normalization(
            d["X_val"],
            d["y_val"],
            epsilon=(
                candidate["normalization"]["epsilon"]
            ),
            min_std=(
                candidate["normalization"]["min_std"]
            )
        )

        classifier.save_normalization(
            directory
        )

        # ==================================
        # VALIDATION PREDICTION ONLY
        # ==================================

        predictions = classifier.predict(
            d["X_val"]
        )

        val_accuracy = accuracy_score(
            d["y_val"],
            predictions
        )

        val_macro_f1 = f1_score(
            d["y_val"],
            predictions,
            labels=known_classes,
            average="macro",
            zero_division=0
        )

        train_seconds = float(
            sum(training_times.values())
        )

        record = {
            "candidate": candidate_name,
            "latent_dim": int(latent_dim),
            "learning_rate": float(learning_rate),
            "val_accuracy": float(val_accuracy),
            "val_macro_f1": float(val_macro_f1),
            "train_seconds": train_seconds,
            "config": candidate
        }

        records.append(record)

        print("\nCANDIDATE RESULTS")

        print(
            f"Validation Accuracy: "
            f"{val_accuracy:.6f}"
        )

        print(
            f"Validation Macro-F1: "
            f"{val_macro_f1:.6f}"
        )

        print(
            f"Training time: "
            f"{train_seconds:.2f}s"
        )

    # ======================================
    # 5. SELECT BEST CONFIG
    # ======================================

    best = max(
        records,
        key=lambda r: (
            r["val_macro_f1"],
            r["val_accuracy"],
            -r["latent_dim"]
        )
    )

    result = {
        "dataset": dataset_name,
        "holdout_id": (
            int(holdout_id)
            if holdout_id is not None
            else None
        ),
        "tuning_seed": int(seed),
        "selection_metric": "val_macro_f1",
        "tie_breakers": [
            "val_accuracy",
            "smaller_latent_dim"
        ],
        "candidates": records,
        "best_candidate": best["candidate"],
        "best_val_accuracy": (
            best["val_accuracy"]
        ),
        "best_val_macro_f1": (
            best["val_macro_f1"]
        ),
        "best_config": best["config"]
    }

    # ======================================
    # 6. SAVE TUNING RESULTS
    # ======================================

    save_dir = (
        BASE_DIR
        / "results"
        / "tuning"
    )

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_path = (
        save_dir / f"{dataset_name}.json"
    )

    with open(
        result_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("TUNING COMPLETED:", dataset_name)
    print("=" * 60)

    for record in records:

        print(
            f"Latent={record['latent_dim']:2d} | "
            f"LR={record['learning_rate']:.4f} | "
            f"Accuracy={record['val_accuracy']:.6f} | "
            f"Macro-F1={record['val_macro_f1']:.6f}"
        )

    print("\nBest candidate:", best["candidate"])
    print("Best latent dim:", best["latent_dim"])
    print("Best learning rate:", best["learning_rate"])
    print("Best Macro-F1:", best["val_macro_f1"])
    print("Saved to:", result_path)

    return best["config"], result


# ==========================================
# 7. LOAD BEST CONFIG
# ==========================================

def load_best_config(dataset_name):

    result_path = (
        BASE_DIR
        / "results"
        / "tuning"
        / f"{dataset_name}.json"
    )

    if not result_path.exists():

        raise FileNotFoundError(
            f"Tuning results not found for {dataset_name}"
        )

    with open(
        result_path,
        "r",
        encoding="utf-8"
    ) as f:

        result = json.load(f)

    if result["dataset"] != dataset_name:

        raise ValueError(
            "Dataset mismatch in tuning results."
        )

    return result["best_config"]


# ==========================================
# 8. MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()) + ["all"],
        default="normal"
    )

    args = parser.parse_args()

    config = load_config()

    if args.dataset == "all":

        for dataset_name in DATASETS:

            tune_dataset(
                dataset_name,
                config
            )

    else:

        tune_dataset(
            args.dataset,
            config
        )

    print("\nTUNING PROCESS FINISHED.")
