# models/ae_mlp_hybrid/model.py
from __future__ import annotations

import json
import os
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve
from sklearn.neural_network import MLPClassifier as SklearnMLP
from torch.utils.data import DataLoader, TensorDataset

SUSPICIOUS_LABEL = -1

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_youden_threshold(
    scores: np.ndarray,
    y_true_bin: np.ndarray,
    min_proxy_samples: int = 30,
    fallback_quantile: float = 0.95,
) -> Tuple[float, bool]:
    """Select threshold maximizing Youden's J (TPR - FPR) on validation data only.
    Returns (threshold, used_fallback).
    """
    n_pos = int(np.sum(y_true_bin == 1))
    n_neg = int(np.sum(y_true_bin == 0))
    if n_pos < min_proxy_samples or n_neg < min_proxy_samples:
        neg_scores = scores[y_true_bin == 0]
        base = neg_scores if len(neg_scores) > 0 else scores
        return float(np.quantile(base, fallback_quantile)), True

    fpr, tpr, thresholds = roc_curve(y_true_bin, scores)
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    thr = float(thresholds[best_idx])
    if not np.isfinite(thr):
        thr = float(np.max(scores))
    return thr, False


class SklearnMLPStub:
    """Drop-in stub matching the Section 5 MLPClassifier interface."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, seed: int = 0):
        self.config = config or {}
        self.seed = seed
        self.classes_: Optional[np.ndarray] = None
        hidden = tuple(self.config.get("hidden_dims", [128, 64]))
        lr = float(self.config.get("lr", 1e-3))
        max_iter = int(self.config.get("max_epochs", 50))
        alpha = float(self.config.get("weight_decay", 1e-4))
        batch_size = int(self.config.get("batch_size", 256))
        self.model = SklearnMLP(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            alpha=alpha,
            batch_size=batch_size,
            learning_rate_init=lr,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=int(self.config.get("patience", 7)),
            random_state=seed,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        class_weight: Optional[np.ndarray] = None,
    ) -> "SklearnMLPStub":
        del X_val, y_val, class_weight  # sklearn MLPClassifier does not accept sample weights in fit
        self.classes_ = np.unique(y_train)
        y_idx = np.searchsorted(self.classes_, y_train)
        self.model.fit(X_train, y_idx)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        pred_idx = np.argmax(proba, axis=1)
        return self.classes_[pred_idx]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "mlp_stub.pkl", "wb") as f:
            pickle.dump({"model": self.model, "classes_": self.classes_, "config": self.config, "seed": self.seed}, f)

    @classmethod
    def load(cls, directory: str | Path) -> "SklearnMLPStub":
        with open(Path(directory) / "mlp_stub.pkl", "rb") as f:
            state = pickle.load(f)
        obj = cls(config=state["config"], seed=state["seed"])
        obj.model = state["model"]
        obj.classes_ = state["classes_"]
        return obj


def _build_mlp(config: Dict[str, Any], seed: int, use_stub: bool = True):
    if use_stub:
        return SklearnMLPStub(config=config, seed=seed)
    try:
        from models.mlp.model import MLPClassifier as RealMLPClassifier

        cfg = dict(config)
        cfg["seed"] = seed
        return RealMLPClassifier(cfg)
    except ImportError as exc:
        raise ImportError(
            "Could not import models.mlp.model.MLPClassifier. "
            "Set use_mlp_stub: true in config.yaml until models/mlp is merged."
        ) from exc


class BenignAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        enc_layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: List[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class HybridIDS:
    """Two-stage Hybrid IDS: MLP classifier + benign-only PyTorch Autoencoder."""

    SUSPICIOUS_LABEL = -1

    def __init__(self, config: Dict[str, Any], seed: int = 0, device: Optional[str] = None):
        self.config = config
        self.seed = seed
        self.use_mlp_stub = bool(config.get("use_mlp_stub", True))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.mlp = _build_mlp(config.get("mlp", {}), seed=seed, use_stub=self.use_mlp_stub)
        self.ae: Optional[BenignAutoencoder] = None
        self.input_dim: Optional[int] = None
        self.classes_: Optional[np.ndarray] = None

        self.mlp_threshold: Optional[float] = None
        self.ae_threshold: Optional[float] = None
        self.threshold_warnings: List[str] = []
        self.ae_history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def _fit_ae(self, X_train_benign: np.ndarray, X_val_benign: np.ndarray) -> None:
        ae_cfg = self.config.get("ae", {})
        self.input_dim = int(X_train_benign.shape[1])
        self.ae = BenignAutoencoder(
            input_dim=self.input_dim,
            hidden_dims=list(ae_cfg.get("hidden_dims", [64, 32])),
            latent_dim=int(ae_cfg.get("latent_dim", 16)),
            dropout=float(ae_cfg.get("dropout", 0.1)),
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.ae.parameters(),
            lr=float(ae_cfg.get("lr", 1e-3)),
            weight_decay=float(ae_cfg.get("weight_decay", 1e-5)),
        )
        criterion = nn.MSELoss()

        train_ds = TensorDataset(torch.tensor(X_train_benign, dtype=torch.float32))
        batch_size = int(ae_cfg.get("batch_size", 256))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        X_val_t = torch.tensor(X_val_benign, dtype=torch.float32, device=self.device)
        max_epochs = int(ae_cfg.get("max_epochs", 60))
        patience = int(ae_cfg.get("patience", 8))

        best_val = float("inf")
        best_state = None
        wait = 0
        self.ae_history = {"train_loss": [], "val_loss": []}

        for _ in range(max_epochs):
            self.ae.train()
            batch_losses = []
            for (bx,) in train_loader:
                bx = bx.to(self.device)
                optimizer.zero_grad()
                recon = self.ae(bx)
                loss = criterion(recon, bx)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            self.ae.eval()
            with torch.no_grad():
                val_recon = self.ae(X_val_t)
                val_loss = float(criterion(val_recon, X_val_t).item())

            self.ae_history["train_loss"].append(float(np.mean(batch_losses)))
            self.ae_history["val_loss"].append(val_loss)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.ae.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            self.ae.load_state_dict(best_state)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        class_weight: Optional[np.ndarray] = None,
    ) -> "HybridIDS":
        set_global_seed(self.seed)
        self.classes_ = np.unique(y_train)

        # Stage 1: train MLP on all known classes
        self.mlp.fit(X_train, y_train, X_val, y_val, class_weight=class_weight)

        # Stage 2: train Autoencoder strictly on BENIGN flows (id == 0)
        benign_train = X_train[y_train == 0]
        benign_val = X_val[y_val == 0]
        if len(benign_train) == 0 or len(benign_val) == 0:
            raise ValueError("Benign-only Autoencoder requires BENIGN (id == 0) samples in train and val.")
        self._fit_ae(benign_train, benign_val)

        # Calibrate both thresholds strictly on val
        self.calibrate_thresholds(X_val, y_val)
        return self

    def calibrate_thresholds(self, X_val: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
        min_proxy = int(self.config.get("min_proxy_samples", 30))
        q = float(self.config.get("fallback_quantile", 0.95))
        self.threshold_warnings = []

        # 1) MLP confidence threshold: score = 1 - max_prob; proxy = misclassified val flows
        mlp_scores = self.mlp_suspicious_score(X_val)
        mlp_pred = self.mlp.predict(X_val)
        is_wrong = (mlp_pred != y_val).astype(np.int64)
        self.mlp_threshold, fb_mlp = _select_youden_threshold(mlp_scores, is_wrong, min_proxy, q)
        if fb_mlp:
            self.threshold_warnings.append("MLP proxy group < min_proxy_samples; used fallback quantile.")

        # 2) AE threshold: reconstruction MSE; proxy = known attacks on val
        ae_scores = self.ae_reconstruction_error(X_val)
        is_attack = (y_val != 0).astype(np.int64)
        self.ae_threshold, fb_ae = _select_youden_threshold(ae_scores, is_attack, min_proxy, q)
        if fb_ae:
            self.threshold_warnings.append("AE proxy group < min_proxy_samples; used fallback quantile.")

        # Avoid division by zero when computing normalized score
        self.mlp_threshold = max(float(self.mlp_threshold), 1e-8)
        self.ae_threshold = max(float(self.ae_threshold), 1e-8)
        return self.mlp_threshold, self.ae_threshold

    def mlp_suspicious_score(self, X: np.ndarray) -> np.ndarray:
        proba = self.mlp.predict_proba(X)
        return 1.0 - np.max(proba, axis=1)

    def ae_reconstruction_error(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        assert self.ae is not None, "Autoencoder is not trained or loaded."
        self.ae.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                bx = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=self.device)
                recon = self.ae(bx)
                mse = torch.mean((bx - recon) ** 2, dim=1)
                errors.append(mse.cpu().numpy())
        return np.concatenate(errors, axis=0) if errors else np.empty((0,), dtype=np.float32)

    def predict_components(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        proba = self.mlp.predict_proba(X)
        mlp_pred = self.classes_[np.argmax(proba, axis=1)]
        mlp_score = 1.0 - np.max(proba, axis=1)
        ae_error = self.ae_reconstruction_error(X)

        t_mlp = float(self.mlp_threshold)
        t_ae = float(self.ae_threshold)

        # Unified continuous score aligned with routing rule: flagged iff score > 1.0
        norm_mlp = mlp_score / t_mlp
        norm_ae = np.where(mlp_pred == 0, ae_error / t_ae, 0.0)
        hybrid_score = np.maximum(norm_mlp, norm_ae)
        is_suspicious = hybrid_score > 1.0

        # Routing rule:
        # - confident attack -> attack class
        # - confident benign + low AE error -> BENIGN (0)
        # - otherwise -> SUSPICIOUS (-1)
        hybrid_pred = np.where(is_suspicious, self.SUSPICIOUS_LABEL, mlp_pred)

        return {
            "mlp_proba": proba,
            "mlp_pred": mlp_pred,
            "mlp_score": mlp_score,
            "ae_error": ae_error,
            "hybrid_score": hybrid_score,
            "is_suspicious": is_suspicious,
            "hybrid_pred": hybrid_pred,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["hybrid_pred"]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.mlp.save(d / "mlp")
        assert self.ae is not None
        torch.save(self.ae.state_dict(), d / "ae_weights.pt")
        meta = {
            "config": self.config,
            "seed": self.seed,
            "use_mlp_stub": self.use_mlp_stub,
            "input_dim": self.input_dim,
            "classes_": self.classes_.tolist() if self.classes_ is not None else [],
            "mlp_threshold": self.mlp_threshold,
            "ae_threshold": self.ae_threshold,
            "threshold_warnings": self.threshold_warnings,
            "ae_history": self.ae_history,
        }
        with open(d / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str | Path, device: Optional[str] = None) -> "HybridIDS":
        d = Path(directory)
        with open(d / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(config=meta["config"], seed=meta["seed"], device=device)
        obj.input_dim = int(meta["input_dim"])
        obj.classes_ = np.array(meta["classes_"], dtype=np.int64)
        obj.mlp_threshold = float(meta["mlp_threshold"])
        obj.ae_threshold = float(meta["ae_threshold"])
        obj.threshold_warnings = meta.get("threshold_warnings", [])
        obj.ae_history = meta.get("ae_history", {"train_loss": [], "val_loss": []})

        if obj.use_mlp_stub:
            obj.mlp = SklearnMLPStub.load(d / "mlp")
        else:
            from models.mlp.model import MLPClassifier as RealMLPClassifier

            obj.mlp = RealMLPClassifier.load(d / "mlp")

        ae_cfg = obj.config.get("ae", {})
        obj.ae = BenignAutoencoder(
            input_dim=obj.input_dim,
            hidden_dims=list(ae_cfg.get("hidden_dims", [64, 32])),
            latent_dim=int(ae_cfg.get("latent_dim", 16)),
            dropout=float(ae_cfg.get("dropout", 0.1)),
        ).to(obj.device)
        obj.ae.load_state_dict(torch.load(d / "ae_weights.pt", map_location=obj.device))
        obj.ae.eval()
        return obj