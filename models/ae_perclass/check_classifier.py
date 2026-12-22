from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from data.data import load_split
from models.ae_perclass.classifier import PerClassAutoencoder
from models.ae_perclass.train import load_config


if __name__ == "__main__":

    base_dir = Path(__file__).resolve().parent

    directory = (
        base_dir / "artifacts" / "normal" / "seed0"
    )

    config = load_config()

    d = load_split("normal")

    classifier = PerClassAutoencoder.load(directory)

    assert np.array_equal(
        classifier.classes_,
        np.unique(d["y_train"])
    )

    print("Known classes:", classifier.classes_)

    print("\nFitting normalization...")

    classifier.fit_normalization(
        d["X_val"],
        d["y_val"],
        epsilon=config["normalization"]["epsilon"],
        min_std=config["normalization"]["min_std"]
    )

    classifier.save_normalization(directory)

    print("\nPredicting validation set...")

    predictions, suspicious, scores = (
        classifier.predict_with_scores(d["X_val"])
    )

    assert scores.shape == (
        len(d["X_val"]),
        len(classifier.classes_)
    )

    assert np.all(
        np.isin(predictions, classifier.classes_)
    )

    assert np.all(np.isfinite(suspicious))

    print("Score matrix shape:", scores.shape)
    print("Prediction shape:", predictions.shape)
    print("Suspicious score shape:", suspicious.shape)

    print("Predicted classes:", np.unique(predictions))

    print(
        "Validation Accuracy:",
        accuracy_score(d["y_val"], predictions)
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

    print("\nClassification Report:")

    print(
        classification_report(
            d["y_val"],
            predictions,
            labels=classifier.classes_,
            target_names=[
                d["classes"][int(c)]
                for c in classifier.classes_
            ],
            zero_division=0
        )
    )

    print("Classifier check completed.")