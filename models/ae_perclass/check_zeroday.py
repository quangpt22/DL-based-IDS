
from pathlib import Path

import numpy as np

from sklearn.metrics import accuracy_score, f1_score

from data.data import load_split

from models.ae_perclass.train import (
    load_config,
    train_perclass
)

from models.ae_perclass.classifier import (
    PerClassAutoencoder
)

from models.ae_perclass.threshold import (
    select_threshold,
    apply_threshold,
    save_threshold
)


if __name__ == "__main__":

    base_dir = Path(__file__).resolve().parent

    config = load_config()

    holdout = "DDoS"
    dataset_name = "zeroday_DDoS"
    seed = 0

    # ==========================================
    # 1. LOAD ZERO-DAY DATASET
    # ==========================================

    d = load_split("zeroday", holdout)

    holdout_id = d["classes"].index(holdout)

    known_classes = np.unique(d["y_train"])

    assert holdout_id not in d["y_train"]
    assert holdout_id not in d["y_val"]

    print("Dataset:", dataset_name)
    print("Held-out class:", holdout)
    print("Held-out ID:", holdout_id)
    print("Known classes:", known_classes)
    print("Number of known classes:", len(known_classes))

    # ==========================================
    # 2. TRAIN KNOWN-CLASS AUTOENCODERS
    # ==========================================

    directory = (
        base_dir
        / "artifacts"
        / dataset_name
        / f"seed{seed}"
    )

    train_perclass(
        d=d,
        config=config,
        dataset_name=dataset_name,
        seed=seed
    )

    # ==========================================
    # 3. LOAD CLASSIFIER
    # ==========================================

    classifier = PerClassAutoencoder.load(directory)

    assert np.array_equal(
        classifier.classes_,
        known_classes
    )

    assert holdout_id not in classifier.classes_

    # ==========================================
    # 4. FIT NORMALIZATION
    # ==========================================

    classifier.fit_normalization(
        d["X_val"],
        d["y_val"],
        epsilon=config["normalization"]["epsilon"],
        min_std=config["normalization"]["min_std"]
    )

    classifier.save_normalization(directory)

    # ==========================================
    # 5. VALIDATION PREDICTION
    # ==========================================

    predictions, scores, matrix = (
        classifier.predict_with_scores(
            d["X_val"]
        )
    )

    assert holdout_id not in predictions

    print("\nValidation score matrix:", matrix.shape)

    print(
        "Validation Accuracy:",
        accuracy_score(
            d["y_val"],
            predictions
        )
    )

    print(
        "Validation Macro-F1:",
        f1_score(
            d["y_val"],
            predictions,
            labels=classifier.classes_,
            average="macro",
            zero_division=0
        )
    )

    # ==========================================
    # 6. SELECT THRESHOLD
    # ==========================================

    threshold, threshold_info = select_threshold(
        y_val=d["y_val"],
        predictions=predictions,
        suspicious_scores=scores,
        min_proxy_samples=(
            config["threshold"]["min_proxy_samples"]
        )
    )

    save_threshold(directory, threshold_info)

    # ==========================================
    # 7. APPLY THRESHOLD ON VALIDATION
    # ==========================================

    final_predictions, flagged = apply_threshold(
        predictions,
        scores,
        threshold
    )

    print("\n" + "=" * 50)
    print("ZERO-DAY VALIDATION CHECK")
    print("=" * 50)

    print("Held-out class:", holdout)
    print("Known classifiers:", len(classifier.classes_))
    print("Threshold:", threshold)

    for key, value in threshold_info.items():
        print(f"{key}: {value}")

    print("Validation flagged:", int(np.sum(flagged)))
    print("Total validation samples:", len(flagged))

    print("Zero-day validation check completed.")
