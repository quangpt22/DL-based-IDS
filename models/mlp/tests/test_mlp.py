import numpy as np
import pytest

from models.mlp.model import MLPClassifier


def test_gradient_check():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 5))
    y_idx = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    sw = np.array([1.0, 2.0, 0.5, 1.0, 2.0, 0.5], dtype=np.float64)

    model = MLPClassifier({"hidden_dims": [8, 6], "weight_decay": 1e-3, "seed": 0})
    model._init_params(5, 3, rng)

    probs, cache = model._forward(X)
    grads = model._backward(cache, y_idx, sw)

    eps = 1e-6
    for k, arr in model.params.items():
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = arr[idx]

            arr[idx] = orig + eps
            lp = model._compute_loss(model._forward(X)[0], y_idx, sw)

            arr[idx] = orig - eps
            lm = model._compute_loss(model._forward(X)[0], y_idx, sw)

            arr[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)

            assert np.isclose(grads[k][idx], num_g, rtol=1e-4, atol=1e-6), (
                f"Gradient mismatch in {k}{idx}: analytic={grads[k][idx]}, numeric={num_g}"
            )
            it.iternext()


def test_softmax_numerical_stability():
    logits = np.array(
        [
            [1000.0, 1001.0, 999.0],
            [-1000.0, -999.0, -1001.0],
            [1e4, -1e4, 0.0],
        ],
        dtype=np.float64,
    )
    probs = MLPClassifier._softmax(logits)
    assert probs.shape == logits.shape
    assert not np.isnan(probs).any()
    assert not np.isinf(probs).any()
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_overfit_small_batch():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 8))
    y = np.array([0, 1, 2] * 8, dtype=np.int64)

    model = MLPClassifier(
        {
            "hidden_dims": [64, 32],
            "lr": 5e-3,
            "batch_size": 24,
            "epochs": 250,
            "patience": 250,
            "weight_decay": 0.0,
            "seed": 7,
        }
    ).fit(X, y, X, y)

    preds = model.predict(X)
    acc = np.mean(preds == y)
    assert acc >= 0.95, f"Expected to overfit small batch, got accuracy={acc}"


def test_missing_class_mapping_save_load_and_reproducibility(tmp_path):
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(120, 6))
    X_val = rng.normal(size=(40, 6))
    # Simulate global IDs with gap (missing class 2, like zeroday_DDoS)
    y_train = rng.choice([0, 1, 3, 4], size=120)
    y_val = rng.choice([0, 1, 3, 4], size=40)
    class_weight = np.array([1.0, 2.0, 0.0, 1.5, 3.0], dtype=np.float64)

    cfg = {"hidden_dims": [24, 12], "lr": 1e-3, "batch_size": 32, "epochs": 10, "seed": 1}
    m1 = MLPClassifier(cfg).fit(X_train, y_train, X_val, y_val, class_weight=class_weight)
    m2 = MLPClassifier(cfg).fit(X_train, y_train, X_val, y_val, class_weight=class_weight)

    assert np.array_equal(m1.classes_, np.array([0, 1, 3, 4]))

    probs1 = m1.predict_proba(X_val)
    probs2 = m2.predict_proba(X_val)
    assert probs1.shape == (40, 4)
    assert np.allclose(probs1.sum(axis=1), 1.0)
    assert np.allclose(probs1, probs2)

    preds = m1.predict(X_val)
    assert set(preds).issubset({0, 1, 3, 4})

    save_dir = tmp_path / "mlp_ckpt"
    m1.save(save_dir)
    loaded = MLPClassifier.load(save_dir)

    assert np.array_equal(loaded.classes_, m1.classes_)
    assert np.allclose(loaded.predict_proba(X_val), probs1)
    assert np.array_equal(loaded.predict(X_val), preds)


@pytest.mark.parametrize("method", ["max_prob", "energy"])
def test_suspicious_score_shape_and_finite(method):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(30, 5))
    y = rng.choice([0, 1, 2], size=30)

    model = MLPClassifier({"hidden_dims": [16], "epochs": 3, "seed": 0}).fit(X, y, X, y)
    scores = model.suspicious_score(X, method=method)
    assert scores.shape == (30,)
    assert np.isfinite(scores).all()