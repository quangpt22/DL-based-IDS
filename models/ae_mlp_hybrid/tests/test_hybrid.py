# models/ae_mlp_hybrid/tests/test_hybrid.py
from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from models.ae_mlp_hybrid.evaluate import evaluate_normal, evaluate_zeroday
from models.ae_mlp_hybrid.model import HybridIDS
from models.ae_mlp_hybrid.run_all import _mean_std_cols
from models.ae_mlp_hybrid.train import tune_on_val


class _FakeMLP:
    classes_ = np.array([0, 2, 4])

    def __init__(self, proba: np.ndarray):
        self._proba = proba
        self.saved_dir: Path | None = None

    def fit(self, X_train, y_train, X_val, y_val, class_weight=None):
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self._proba, axis=1)]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.saved_dir = d

    @classmethod
    def load(cls, directory: str | Path):
        return cls(np.array([[1.0, 0.0, 0.0]]))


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


def _tiny_cfg(use_mlp_stub: bool = True):
    return {
        "use_mlp_stub": use_mlp_stub,
        "mlp": {
            "hidden_dims": [16],
            "lr": 1e-2,
            "batch_size": 32,
            "epochs": 100,
            "patience": 5,
            "weight_decay": 0.0,
        },
        "ae": {
            "hidden_dims": [8],
            "latent_dim": 4,
            "lr": 1e-2,
            "batch_size": 32,
            "epochs": 100,
            "patience": 5,
            "dropout": 0.0,
            "weight_decay": 0.0,
        },
        "tuning": {
            "enabled": True,
            "mlp_hidden_dims": [[16], [32, 16]],
            "ae_latent_dims": [4, 8],
            "epochs": 5,
            "patience": 2,
        },
        "min_proxy_samples": 5,
        "fallback_quantile": 0.9,
    }


def test_decision_rule_and_unified_score():
    proba = np.array(
        [
            [0.05, 0.90, 0.05],  # mlp_score = 0.10 (<= 0.30), pred = 2
            [0.92, 0.04, 0.04],  # mlp_score = 0.08 (<= 0.30), pred = 0
            [0.95, 0.03, 0.02],  # mlp_score = 0.05 (<= 0.30), pred = 0
            [0.40, 0.35, 0.25],  # mlp_score = 0.60 (> 0.30), pred = 0
        ]
    )
    ae_err = np.array([10.0, 2.0, 0.2, 0.1])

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


def test_real_mlp_wiring_and_epochs_propagation():
    cfg = _tiny_cfg(use_mlp_stub=False)
    cfg["mlp"].pop("epochs", None)
    cfg["mlp"]["max_epochs"] = 100
    seen_cfgs = []

    class _RealMLPAdapter(_FakeMLP):
        def __init__(self, config):
            seen_cfgs.append(copy.deepcopy(config))
            super().__init__(np.array([[0.9, 0.1, 0.0]]))

    with patch("models.mlp.model.MLPClassifier", _RealMLPAdapter, create=True):
        model = HybridIDS(cfg, seed=3)

    assert model.use_mlp_stub is False
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0]["epochs"] == 100
    assert seen_cfgs[0]["seed"] == 3


def test_tune_preserves_locked_overrides():
    X_tr, y_tr, X_va, y_va = _make_synthetic_data()
    cfg = _tiny_cfg(use_mlp_stub=True)
    w = np.ones(3, dtype=np.float32)

    tuned = tune_on_val(
        base_config=cfg,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        w_multi=w,
        seed=0,
        locked_overrides={"mlp": {"hidden_dims": [256, 128]}},
    )

    assert tuned["mlp"]["hidden_dims"] == [256, 128]
    assert tuned["mlp"]["epochs"] == 100
    assert tuned["ae"]["epochs"] == 100


def test_evaluate_schemas_and_ddof1_summary(tmp_path: Path):
    X_tr, y_tr, X_va, y_va = _make_synthetic_data()
    cfg = _tiny_cfg(use_mlp_stub=True)
    model = HybridIDS(cfg, seed=0).fit(X_tr, y_tr, X_va, y_va)
    classes = ["BENIGN", "AttackA", "AttackB"]

    normal_split = {"X_test": X_va, "y_test": y_va, "classes": classes}
    m_norm = evaluate_normal(model, normal_split, seed=0, train_seconds=1.2, out_dir=tmp_path / "normal")
    for key in (
        "accuracy",
        "weighted_f1",
        "benign_fpr",
        "attack_detection_rate",
        "per_class",
        "thresholds",
        "config",
    ):
        assert key in m_norm

    zd_split = {
        "X_val": X_va,
        "y_val": y_va,
        "X_test": X_va,
        "y_test": y_va,
        "classes": classes,
    }
    m_zd = evaluate_zeroday(
        model,
        zd_split,
        dataset_name="zeroday_AttackB",
        seed=0,
        train_seconds=1.5,
        out_dir=tmp_path / "zd",
    )
    assert "destination_breakdown" in m_zd
    assert "thresholds" in m_zd
    assert "config" in m_zd
    assert set(m_zd["ablation"]["hybrid"].keys()) == {
        "auroc",
        "detection_rate",
        "false_alarm_rate",
        "open_set_macro_f1",
    }

    cols = _mean_std_cols("macro_f1", [0.8, 0.9])
    assert np.isclose(cols["macro_f1_mean"], 0.85)
    assert np.isclose(cols["macro_f1_std"], float(np.std([0.8, 0.9], ddof=1)))