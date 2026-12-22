
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.ae_perclass.train import train_perclass

from models.ae_perclass.classifier import (
    PerClassAutoencoder
)

from models.ae_perclass.threshold import (
    select_threshold,
    save_threshold
)

from models.ae_perclass.evaluate import (
    evaluate_run
)

from models.ae_perclass.tuning import (
    DATASETS,
    load_dataset,
    load_best_config
)


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

SEEDS = [0, 1, 2]


# ==========================================
# 1. EXPERIMENT COMPLETION CHECK
# ==========================================

def is_completed(dataset_name, seed, config):

    directory = RESULTS_DIR / dataset_name

    required_files = [
        directory / f"seed{seed}.json",
        directory / f"seed{seed}_confusion_matrix.csv",
        directory / f"seed{seed}_confusion_matrix.png",
        directory / f"seed{seed}_class_accuracy.csv"
    ]

    if not all(
        path.exists() for path in required_files
    ):
        return False

    try:

        with open(
            required_files[0],
            "r",
            encoding="utf-8"
        ) as f:

            result = json.load(f)

    except (OSError, json.JSONDecodeError):

        return False

    if dataset_name == "normal":

        required_metrics = [
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "benign_false_positive_rate",
            "attack_detection_rate"
        ]

    else:

        required_metrics = [
            "auroc",
            "detection_rate",
            "false_alarm_rate",
            "destination_breakdown",
            "open_set_macro_f1",
            "known_macro_f1"
        ]

    return (
        result.get("dataset") == dataset_name
        and result.get("seed") == seed
        and result.get("config") == config
        and all(
            key in result
            for key in required_metrics
        )
    )


# ==========================================
# 2. RUN ONE EXPERIMENT
# ==========================================

def run_experiment(
    dataset_name,
    seed,
    config,
    d,
    holdout_id
):

    print("\n" + "=" * 60)
    print("RUNNING FINAL EXPERIMENT")
    print("Dataset:", dataset_name)
    print("Seed:", seed)
    print("Latent dimension:", config["model"]["latent_dim"])
    print("Learning rate:", config["training"]["learning_rate"])
    print("=" * 60)

    known_classes = np.unique(
        d["y_train"]
    )

    if holdout_id is not None:

        assert holdout_id not in d["y_train"]
        assert holdout_id not in d["y_val"]

    # ======================================
    # TRAIN AUTOENCODERS
    # ======================================

    _, _, _, training_times = (
        train_perclass(
            d=d,
            config=config,
            dataset_name=dataset_name,
            seed=seed
        )
    )

    train_seconds = float(
        sum(training_times.values())
    )

    directory = (
        BASE_DIR
        / "artifacts"
        / dataset_name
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

        assert holdout_id not in classifier.classes_

    # ======================================
    # FIT NORMALIZATION ON VALIDATION
    # ======================================

    print("\nFitting normalization...")

    classifier.fit_normalization(
        d["X_val"],
        d["y_val"],
        epsilon=config["normalization"]["epsilon"],
        min_std=config["normalization"]["min_std"]
    )

    classifier.save_normalization(
        directory
    )

    # ======================================
    # THRESHOLD SELECTION
    # ======================================

    threshold = None
    threshold_info = None

    if holdout_id is not None:

        print("\nSelecting threshold...")

        val_predictions, val_scores, _ = (
            classifier.predict_with_scores(
                d["X_val"]
            )
        )

        threshold, threshold_info = (
            select_threshold(
                y_val=d["y_val"],
                predictions=val_predictions,
                suspicious_scores=val_scores,
                min_proxy_samples=(
                    config["threshold"]["min_proxy_samples"]
                )
            )
        )

        save_threshold(
            directory,
            threshold_info
        )

        print("Selected threshold:", threshold)

        print(
            "Threshold method:",
            threshold_info["method"]
        )

    # ======================================
    # FINAL TEST EVALUATION
    # ======================================

    print("\nEvaluating final test set...")

    metrics = evaluate_run(
        classifier=classifier,
        d=d,
        dataset_name=dataset_name,
        seed=seed,
        config=config,
        train_seconds=train_seconds,
        threshold=threshold,
        holdout_id=holdout_id,
        threshold_info=threshold_info
    )

    # ======================================
    # PRINT FINAL RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print("Dataset:", dataset_name)
    print("Seed:", seed)
    print("=" * 60)

    if holdout_id is None:

        print(
            "Accuracy:",
            metrics["accuracy"]
        )

        print(
            "Macro-F1:",
            metrics["macro_f1"]
        )

        print(
            "Weighted-F1:",
            metrics["weighted_f1"]
        )

        print(
            "Benign FPR:",
            metrics["benign_false_positive_rate"]
        )

        print(
            "Attack detection rate:",
            metrics["attack_detection_rate"]
        )

    else:

        print(
            "AUROC:",
            metrics["auroc"]
        )

        print(
            "Detection rate:",
            metrics["detection_rate"]
        )

        print(
            "False alarm rate:",
            metrics["false_alarm_rate"]
        )

        print(
            "Open-set Macro-F1:",
            metrics["open_set_macro_f1"]
        )

        print(
            "Known Macro-F1:",
            metrics["known_macro_f1"]
        )

    print(
        "Training seconds:",
        metrics["train_seconds"]
    )

    print(
        "Inference seconds:",
        metrics["inference_seconds"]
    )

    return metrics


# ==========================================
# 3. AGGREGATE MEAN AND STANDARD DEVIATION
# ==========================================

def generate_summary():

    metric_names = [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "benign_false_positive_rate",
        "attack_detection_rate",
        "auroc",
        "detection_rate",
        "false_alarm_rate",
        "open_set_macro_f1",
        "known_macro_f1",
        "threshold",
        "train_seconds",
        "inference_seconds",
        "inference_ms_per_flow"
    ]

    summary_rows = []

    class_rows = []

    total_completed = 0

    for dataset_name in DATASETS:

        try:

            config = load_best_config(
                dataset_name
            )

        except FileNotFoundError:

            print(
                "Missing tuning result:",
                dataset_name
            )

            continue

        records = []

        for seed in SEEDS:

            if not is_completed(
                dataset_name,
                seed,
                config
            ):

                print(
                    f"Missing or incomplete: "
                    f"{dataset_name}, seed{seed}"
                )

                continue

            result_path = (
                RESULTS_DIR
                / dataset_name
                / f"seed{seed}.json"
            )

            with open(
                result_path,
                "r",
                encoding="utf-8"
            ) as f:

                record = json.load(f)

            records.append(record)

        total_completed += len(records)

        if not records:
            continue

        # Common information

        row = {
            "model": "ae_perclass",
            "dataset": dataset_name,
            "n_seeds": len(records),
            "complete": len(records) == len(SEEDS),
            "latent_dim": (
                config["model"]["latent_dim"]
            ),
            "learning_rate": (
                config["training"]["learning_rate"]
            )
        }

        # Aggregate numeric metrics

        for metric in metric_names:

            values = [
                r[metric]
                for r in records
                if r.get(metric) is not None
            ]

            if not values:

                row[f"{metric}_mean"] = None
                row[f"{metric}_std"] = None

                continue

            row[f"{metric}_mean"] = float(
                np.mean(values)
            )

            row[f"{metric}_std"] = (
                float(np.std(values, ddof=1))
                if len(values) > 1
                else None
            )

        summary_rows.append(row)

        # Aggregate per-class accuracies

        class_names = sorted({
            name
            for record in records
            for name in record.get(
                "accuracy_per_class", {}
            )
        })

        for class_name in class_names:

            values = [
                record["accuracy_per_class"][class_name]
                for record in records
                if record.get(
                    "accuracy_per_class", {}
                ).get(class_name) is not None
            ]

            if not values:
                continue

            class_rows.append({
                "dataset": dataset_name,
                "class": class_name,
                "n_seeds": len(values),
                "accuracy_mean": float(
                    np.mean(values)
                ),
                "accuracy_std": (
                    float(np.std(values, ddof=1))
                    if len(values) > 1
                    else None
                )
            })

    if not summary_rows:

        print("No completed experiments found.")

        return

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        RESULTS_DIR / "summary.csv",
        index=False
    )

    class_summary_df = pd.DataFrame(
        class_rows
    )

    class_summary_df.to_csv(
        RESULTS_DIR / "summary_class_accuracy.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print(
        f"\nCompleted experiments: "
        f"{total_completed}/15"
    )

    print(
        "Summary saved:",
        RESULTS_DIR / "summary.csv"
    )

    print(
        "Class accuracy summary saved:",
        RESULTS_DIR / "summary_class_accuracy.csv"
    )

    if total_completed == 15:

        print("\nALL 15 EXPERIMENTS COMPLETED.")

    else:

        print(
            "\nWARNING: Summary is incomplete."
        )


# ==========================================
# 4. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Run AE per-class experiments"
    )

    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()) + ["all"],
        default="all"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=None
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed experiments"
    )

    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Generate summary without training"
    )

    args = parser.parse_args()

    if args.summary_only:

        generate_summary()

        return

    datasets = (
        list(DATASETS.keys())
        if args.dataset == "all"
        else [args.dataset]
    )

    seeds = (
        SEEDS
        if args.seed is None
        else [args.seed]
    )

    # Check tuning configurations before training

    configs = {
        dataset_name: load_best_config(
            dataset_name
        )
        for dataset_name in datasets
    }

    # Run selected experiments

    for dataset_name in datasets:

        config = configs[dataset_name]

        d, holdout_id = load_dataset(
            dataset_name
        )

        for seed in seeds:

            if (
                args.resume
                and is_completed(
                    dataset_name,
                    seed,
                    config
                )
            ):

                print(
                    f"Skipping completed experiment: "
                    f"{dataset_name}, seed{seed}"
                )

                continue

            run_experiment(
                dataset_name=dataset_name,
                seed=seed,
                config=config,
                d=d,
                holdout_id=holdout_id
            )

    generate_summary()


if __name__ == "__main__":

    main()
