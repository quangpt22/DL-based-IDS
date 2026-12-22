
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from models.ae_perclass.model import Autoencoder


class PerClassAutoencoder:

    def __init__(
        self,
        models,
        classes_,
        device,
        batch_size=256
    ):
        self.models = models
        self.classes_ = np.asarray(classes_, dtype=np.int64)
        self.device = device
        self.batch_size = batch_size

        self.means = None
        self.stds = None
        self.epsilon = None

    # ==========================================
    # 1. LOAD TRAINED AUTOENCODERS
    # ==========================================

    @classmethod
    def load(cls, directory):

        directory = Path(directory)

        with open(
            directory / "metadata.json",
            "r",
            encoding="utf-8"
        ) as f:
            metadata = json.load(f)

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        classes_ = np.asarray(
            metadata["classes_"],
            dtype=np.int64
        )

        config = metadata["config"]
        models = {}

        for class_id in classes_:

            class_id = int(class_id)

            model = Autoencoder(
                input_dim=metadata["input_dim"],
                hidden_dims=config["model"]["hidden_dims"],
                latent_dim=config["model"]["latent_dim"]
            ).to(device)

            state = torch.load(
                directory / f"class_{class_id}.pt",
                map_location=device,
                weights_only=True
            )

            model.load_state_dict(state)
            model.eval()

            models[class_id] = model

        classifier = cls(
            models=models,
            classes_=classes_,
            device=device,
            batch_size=config["training"]["batch_size"]
        )

        # Load normalization statistics if available
        norm_path = directory / "normalization.json"

        if norm_path.exists():

            with open(
                norm_path,
                "r",
                encoding="utf-8"
            ) as f:
                norm = json.load(f)

            if norm["classes_"] != classes_.tolist():
                raise ValueError(
                    "Normalization class mismatch."
                )

            classifier.means = np.asarray(
                norm["means"],
                dtype=np.float64
            )

            classifier.stds = np.asarray(
                norm["stds"],
                dtype=np.float64
            )

            classifier.epsilon = norm["epsilon"]

        return classifier

    # ==========================================
    # 2. RECONSTRUCTION ERROR PER FLOW
    # ==========================================

    def reconstruction_errors(self, X, class_id):

        class_id = int(class_id)

        if class_id not in self.models:
            raise ValueError(
                f"Unknown class ID: {class_id}"
            )

        model = self.models[class_id]
        model.eval()

        errors = []

        with torch.no_grad():

            for start in range(
                0,
                len(X),
                self.batch_size
            ):

                batch = torch.as_tensor(
                    X[start:start + self.batch_size],
                    dtype=torch.float32,
                    device=self.device
                )

                x_hat = model(batch)

                # One MSE reconstruction error per flow
                error = torch.mean(
                    (batch - x_hat) ** 2,
                    dim=1
                )

                errors.append(error.cpu().numpy())

        if not errors:
            return np.empty(0, dtype=np.float64)

        return np.concatenate(errors).astype(np.float64)

    # ==========================================
    # 3. FIT NORMALIZATION ON VALIDATION SET
    # ==========================================

    def fit_normalization(
        self,
        X_val,
        y_val,
        epsilon=1e-8,
        min_std=0.1
    ):

        if epsilon <= 0 or min_std <= 0:
            raise ValueError(
                "Invalid normalization parameters."
            )

        means = []
        stds = []

        self.epsilon = float(epsilon)

        for class_id in self.classes_:

            # Only validation samples of the current class
            X_val_c = X_val[y_val == class_id]

            if len(X_val_c) == 0:
                raise ValueError(
                    f"No validation samples for class {class_id}"
                )

            errors = self.reconstruction_errors(
                X_val_c,
                class_id
            )

            # Log transformation
            log_errors = np.log(
                errors + self.epsilon
            )

            if not np.all(np.isfinite(log_errors)):
                raise ValueError(
                    "Non-finite reconstruction error."
                )

            # Estimate class-specific statistics
            mean = float(np.mean(log_errors))
            raw_std = float(np.std(log_errors))

            # Prevent unstable normalization
            std = max(raw_std, min_std)

            if len(X_val_c) < 30 or raw_std < min_std:

                warnings.warn(
                    f"Class {class_id}: "
                    f"small validation set or low variance."
                )

            means.append(mean)
            stds.append(std)

            print(
                f"Class {class_id:2d} | "
                f"N: {len(X_val_c):5d} | "
                f"Mean: {mean:.6f} | "
                f"Std: {std:.6f}"
            )

        self.means = np.asarray(
            means,
            dtype=np.float64
        )

        self.stds = np.asarray(
            stds,
            dtype=np.float64
        )

    # ==========================================
    # 4. NORMALIZED SCORE MATRIX
    # ==========================================

    def score_matrix(self, X):

        if self.means is None or self.stds is None:

            raise RuntimeError(
                "Normalization is not fitted."
            )

        n_samples = len(X)
        n_classes = len(self.classes_)

        scores = np.empty(
            (n_samples, n_classes),
            dtype=np.float64
        )

        for j, class_id in enumerate(self.classes_):

            errors = self.reconstruction_errors(
                X,
                class_id
            )

            log_errors = np.log(
                errors + self.epsilon
            )

            # Class-specific Z-score normalization
            scores[:, j] = (
                log_errors - self.means[j]
            ) / self.stds[j]

        if not np.all(np.isfinite(scores)):

            raise ValueError(
                "Non-finite normalized scores."
            )

        return scores

    # ==========================================
    # 5. PREDICTION AND SUSPICIOUS SCORE
    # ==========================================

    def predict_with_scores(self, X):

        scores = self.score_matrix(X)

        # Find the autoencoder with the lowest score
        best_indices = np.argmin(
            scores,
            axis=1
        )

        # Convert local column indices to global class IDs
        predictions = self.classes_[best_indices]

        # Minimum normalized reconstruction error
        suspicious = np.min(
            scores,
            axis=1
        )

        return predictions, suspicious, scores

    def predict(self, X):

        predictions, _, _ = self.predict_with_scores(X)

        return predictions

    def suspicious_score(self, X):

        scores = self.score_matrix(X)

        return np.min(scores, axis=1)

    # ==========================================
    # 6. SAVE NORMALIZATION STATISTICS
    # ==========================================

    def save_normalization(self, directory):

        if self.means is None or self.stds is None:

            raise RuntimeError(
                "Normalization is not fitted."
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        norm = {
            "classes_": self.classes_.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
            "epsilon": self.epsilon
        }

        with open(
            directory / "normalization.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                norm,
                f,
                indent=4
            )

        print("Normalization saved successfully.")
