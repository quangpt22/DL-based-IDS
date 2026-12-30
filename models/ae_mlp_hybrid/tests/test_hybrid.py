# models/ae_mlp_hybrid/tests/test_hybrid.py
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from models.ae_mlp_hybrid.model import HybridIDS


class _FakeMLP:
    classes_ = np.array([0, 2, 4])

    def __init__(self, proba: np.ndarray):
        self._proba = proba

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self._proba, axis=1)]


def _make_synthetic_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    X_b = rng.normal(0.0, 0.5, size=(80, 12)).astype(np.float32)
    X_a1 = rng.normal(3.0, 0.5, size=(60, 12)).astype(np.float32)
    X_a2 = rng.normal(-3.0, 0.5, size=(60, 12)).astype(np.float32)
    X = np.vstack([X_b, X_a1, X_a2])
    y = np.array([0] * 80 + [2] * 60 + [4] * 60, dtype=np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    return X[:140], y[:140], X[140:], y[140:]


def _tiny_cfg():
    return {
        "use_mlp_stub": True,
        "mlp": {"hidden_dims": [16], "lr": 1e-2, "batch_size": 32, "max_epochs": 15, "patience": 5, "weight_decay": 0.0},
        "ae": {"hidden_dims": [8], "latent_dim": 4, "lr": 1e-2, "batch_size": 32, "max_epochs": 15, "patience": 5, "dropout": 0.0, "weight_decay": 0.0},
        "min_proxy_samples": 5,
        "fallback_quantile": 0.9,
    }


def test_decision_rule_and_unified_score():
    # 4 cases:
    # 0: confident attack -> attack (id 2)
    # 1: confident benign + AE error high -> SUSPICIOUS (-1)
    # 2: confident benign + AE error low -> BENIGN (0)
    # 3: low MLP confidence -> SUSPICIOUS (-1)
    proba = np.array(
        [
            [0.05, 0.90, 0.05],  # mlp_score = 0.10 (<= 0.30), pred = 2
            [0.92, 0.04, 0.04],  # mlp_score = 0.08 (<= 0.30), pred = 0
            [0.95, 0.03, 0.02],  # mlp_score = 0.05 (<= 0.30), pred = 0
            [0.40, 0.35, 0.25],  # mlp_score = 0.60 (> 0.30), pred = 0
        ]
    )
    ae_err = np.array([10.0, 2.0, 0.2, 0.1])  # thr = 1.0

    model = HybridIDS(_tiny_cfg(), seed=0)
    model.classes_ = np.array([0, 2, 4])
    model.mlp = _FakeMLP(proba)
    model.mlp_threshold = 0.30
    model.ae_threshold = 1.00

    with patch.object(model, "ae_reconstruction_error", return_value=ae_err):
        comp = model.predict_components(np.zeros((4, 12), dtype=np.float32))

    assert list(comp["hybrid_pred"]) == [2, -1, 0, -1]
    assert list(comp["is_suspicious"]) == [False, True, False, True]
    assert list(comp["hybrid_score"] > 1.0) == [False, True, False, True]


def test_ae_sees_only_benign_during_fit():
    X_tr, y_tr, X_va, y_va = _make_synthetic_data()
    model = HybridIDS(_tiny_cfg(), seed=0)
    captured = {}

    def _spy(Xb_tr, Xb_va):
        captured["n_tr"] = len(Xb_tr)
        captured["n_va"] = len(Xb_va)
        captured["tr_match"] = np.allclose(Xb_tr, X_tr[y_tr == 0])
        captured["va_match"] = np.allclose(Xb_va, X_va[y_va == 0])
        HybridIDS._fit_ae(model, Xb_tr, Xb_va)

    with patch.object(model, "_fit_ae", side_effect=_spy):
        model.fit(X_tr, y_tr, X_va, y_va)

    assert captured["tr_match"] and captured["va_match"]
    assert captured["n_tr"] == int(np.sum(y_tr == 0))
    assert captured["n_va"] == int(np.sum(y_va == 0))


def test_save_load_and_reproducibility(tmp_path: Path):
    X_tr, y_tr, X_va, y_va = _make_synthetic_data()
    m1 = HybridIDS(_tiny_cfg(), seed=7).fit(X_tr, y_tr, X_va, y_va)
    m2 = HybridIDS(_tiny_cfg(), seed=7).fit(X_tr, y_tr, X_va, y_va)

    p1 = m1.predict_components(X_va)
    p2 = m2.predict_components(X_va)
    assert np.allclose(p1["hybrid_score"], p2["hybrid_score"], atol=1e-5)

    save_dir = tmp_path / "hybrid_ckpt"
    m1.save(save_dir)
    loaded = HybridIDS.load(save_dir)
    pl = loaded.predict_components(X_va)

    assert np.array_equal(p1["hybrid_pred"], pl["hybrid_pred"])
    assert np.allclose(p1["ae_error"], pl["ae_error"], atol=1e-5)