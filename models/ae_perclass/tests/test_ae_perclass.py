
import numpy as np
import pytest
import torch

from copy import deepcopy

import models.ae_perclass.train as train_module

from models.ae_perclass.model import Autoencoder

from models.ae_perclass.train import (
    train_single_ae,
    train_perclass
)

from models.ae_perclass.classifier import (
    PerClassAutoencoder
)

from models.ae_perclass.threshold import (
    select_threshold,
    apply_threshold,
    save_threshold,
    load_threshold
)

from models.ae_perclass.evaluate import (
    evaluate_normal,
    evaluate_zeroday
)


# ==========================================
# 1. TEST CONFIG
# ==========================================

TEST_CONFIG = {
    "model": {
        "hidden_dims": [16, 8],
        "latent_dim": 2
    },
    "training": {
        "learning_rate": 0.01,
        "batch_size": 16,
        "max_epochs": 60,
        "patience": 8
    },
    "normalization": {
        "epsilon": 1e-8,
        "min_std": 0.1
    }
}


# ==========================================
# 2. RUN TESTS ON CPU
# ==========================================

@pytest.fixture(scope="module", autouse=True)
def cpu_environment():

    old_threads = torch.get_num_threads()

    with pytest.MonkeyPatch.context() as mp:

        mp.setattr(
            torch.cuda,
            "is_available",
            lambda: False
        )

        torch.set_num_threads(1)

        try:
            yield

        finally:
            torch.set_num_threads(old_threads)


# ==========================================
# 3. SYNTHETIC DATA
# ==========================================

@pytest.fixture(scope="module")
def synthetic_data():

    rng = np.random.default_rng(42)

    # Known class 0
    X_train_0 = rng.normal(
        loc=-2.0,
        scale=0.15,
        size=(96, 6)
    )

    X_val_0 = rng.normal(
        loc=-2.0,
        scale=0.15,
        size=(32, 6)
    )

    # Known class 2
    # Class 1 is intentionally missing

    X_train_2 = rng.normal(
        loc=2.0,
        scale=0.15,
        size=(96, 6)
    )

    X_val_2 = rng.normal(
        loc=2.0,
        scale=0.15,
        size=(32, 6)
    )

    # Independent known samples for testing

    X_known = np.vstack([
        rng.normal(-2.0, 0.15, size=(32, 6)),
        rng.normal(2.0, 0.15, size=(32, 6))
    ])

    # Unseen synthetic class
    # Well separated from both known clusters

    unseen_center = np.array([
        25.0, -25.0,
        25.0, -25.0,
        25.0, -25.0
    ])

    X_unseen = rng.normal(
        loc=unseen_center,
        scale=0.15,
        size=(32, 6)
    )

    X_train = np.vstack([
        X_train_0,
        X_train_2
    ]).astype(np.float32)

    y_train = np.array(
        [0] * 96 + [2] * 96,
        dtype=np.int64
    )

    X_val = np.vstack([
        X_val_0,
        X_val_2
    ]).astype(np.float32)

    y_val = np.array(
        [0] * 32 + [2] * 32,
        dtype=np.int64
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_known": X_known.astype(np.float32),
        "X_unseen": X_unseen.astype(np.float32),
        "classes": [
            "BENIGN",
            "Unseen",
            "Known Attack"
        ]
    }


# ==========================================
# 4. TRAIN SYNTHETIC CLASSIFIER ONCE
# ==========================================

@pytest.fixture(scope="module")
def trained_classifier(
    synthetic_data,
    tmp_path_factory
):

    root = tmp_path_factory.mktemp(
        "ae_perclass"
    )

    config = deepcopy(TEST_CONFIG)

    with pytest.MonkeyPatch.context() as mp:

        mp.setattr(
            train_module,
            "BASE_DIR",
            root
        )

        train_perclass(
            d=synthetic_data,
            config=config,
            dataset_name="synthetic",
            seed=0
        )

    directory = (
        root
        / "artifacts"
        / "synthetic"
        / "seed0"
    )

    classifier = PerClassAutoencoder.load(
        directory
    )

    classifier.fit_normalization(
        synthetic_data["X_val"],
        synthetic_data["y_val"],
        epsilon=1e-8,
        min_std=0.1
    )

    classifier.save_normalization(
        directory
    )

    return classifier, directory


# ==========================================
# TEST 1: AUTOENCODER OUTPUT SHAPE
# ==========================================

def test_autoencoder_output_shape():

    model = Autoencoder(
        input_dim=6,
        hidden_dims=[16, 8],
        latent_dim=2
    )

    X = torch.randn(10, 6)

    output = model(X)

    assert output.shape == X.shape
    assert torch.isfinite(output).all()


# ==========================================
# TEST 2: CLASSIFIER OUTPUT SHAPES
# ==========================================

def test_classifier_output_shapes(
    trained_classifier,
    synthetic_data
):

    classifier, _ = trained_classifier

    X = synthetic_data["X_known"]

    predictions, suspicious, matrix = (
        classifier.predict_with_scores(X)
    )

    n = len(X)
    k = len(classifier.classes_)

    assert predictions.shape == (n,)
    assert suspicious.shape == (n,)
    assert matrix.shape == (n, k)

    assert np.all(np.isfinite(matrix))
    assert np.all(np.isfinite(suspicious))

    np.testing.assert_allclose(
        suspicious,
        np.min(matrix, axis=1)
    )


# ==========================================
# TEST 3: GLOBAL CLASS ID MAPPING
# ==========================================

def test_global_class_ids(
    trained_classifier,
    synthetic_data
):

    classifier, _ = trained_classifier

    np.testing.assert_array_equal(
        classifier.classes_,
        np.array([0, 2])
    )

    predictions, _, scores = (
        classifier.predict_with_scores(
            synthetic_data["X_known"]
        )
    )

    assert 1 not in predictions

    assert np.all(
        np.isin(predictions, [0, 2])
    )

    expected = classifier.classes_[
        np.argmin(scores, axis=1)
    ]

    np.testing.assert_array_equal(
        predictions,
        expected
    )


# ==========================================
# TEST 4: UNSEEN CLASS SUSPICIOUS SCORE
# ==========================================

def test_unseen_class_higher_score(
    trained_classifier,
    synthetic_data
):

    classifier, _ = trained_classifier

    known_scores = classifier.suspicious_score(
        synthetic_data["X_known"]
    )

    unseen_scores = classifier.suspicious_score(
        synthetic_data["X_unseen"]
    )

    assert np.all(np.isfinite(known_scores))
    assert np.all(np.isfinite(unseen_scores))

    assert (
        np.median(unseen_scores)
        > np.median(known_scores)
    )


# ==========================================
# TEST 5: SMALL CLASS TRAINING
# ==========================================

def test_small_class():

    rng = np.random.default_rng(42)

    X_train = rng.normal(
        size=(3, 6)
    ).astype(np.float32)

    X_val = rng.normal(
        size=(1, 6)
    ).astype(np.float32)

    config = deepcopy(TEST_CONFIG)

    config["training"]["max_epochs"] = 5
    config["training"]["batch_size"] = 16

    model, history, seconds = train_single_ae(
        X_train,
        X_val,
        config,
        seed=0
    )

    classifier = PerClassAutoencoder(
        models={7: model},
        classes_=[7],
        device=torch.device("cpu"),
        batch_size=16
    )

    with pytest.warns(UserWarning):

        classifier.fit_normalization(
            X_val,
            np.array([7]),
            min_std=0.1
        )

    predictions, scores, matrix = (
        classifier.predict_with_scores(X_val)
    )

    assert predictions.shape == (1,)
    assert predictions[0] == 7

    assert matrix.shape == (1, 1)

    assert np.all(np.isfinite(scores))
    assert np.all(
        np.isfinite(history["val_loss"])
    )

    assert seconds >= 0


# ==========================================
# TEST 6: SAVE AND LOAD
# ==========================================

def test_save_load_consistency(
    trained_classifier,
    synthetic_data
):

    classifier, directory = trained_classifier

    X = synthetic_data["X_known"]

    pred_before, score_before, matrix_before = (
        classifier.predict_with_scores(X)
    )

    loaded_classifier = (
        PerClassAutoencoder.load(directory)
    )

    pred_after, score_after, matrix_after = (
        loaded_classifier.predict_with_scores(X)
    )

    np.testing.assert_array_equal(
        pred_before,
        pred_after
    )

    np.testing.assert_allclose(
        score_before,
        score_after,
        rtol=1e-6,
        atol=1e-6
    )

    np.testing.assert_allclose(
        matrix_before,
        matrix_after,
        rtol=1e-6,
        atol=1e-6
    )


# ==========================================
# TEST 7: SEED REPRODUCIBILITY
# ==========================================

def test_seed_reproducibility(
    synthetic_data
):

    config = deepcopy(TEST_CONFIG)

    config["training"]["max_epochs"] = 5

    X_train = synthetic_data["X_train"][:32]
    X_val = synthetic_data["X_val"][:16]

    model_1, history_1, _ = train_single_ae(
        X_train,
        X_val,
        config,
        seed=0
    )

    model_2, history_2, _ = train_single_ae(
        X_train,
        X_val,
        config,
        seed=0
    )

    state_1 = model_1.state_dict()
    state_2 = model_2.state_dict()

    for key in state_1:

        torch.testing.assert_close(
            state_1[key],
            state_2[key],
            rtol=1e-6,
            atol=1e-6
        )

    np.testing.assert_allclose(
        history_1["val_loss"],
        history_2["val_loss"],
        rtol=1e-6,
        atol=1e-6
    )


# ==========================================
# TEST 8: YOUDEN J THRESHOLD
# ==========================================

def test_threshold_selection():

    y_val = np.array([0, 0, 0, 0])

    predictions = np.array([0, 0, 1, 1])

    scores = np.array([
        0.1, 0.2, 0.8, 0.9
    ])

    threshold, info = select_threshold(
        y_val,
        predictions,
        scores,
        min_proxy_samples=2
    )

    final_predictions, flagged = apply_threshold(
        predictions,
        scores,
        threshold
    )

    assert info["method"] == "youden_j"

    np.testing.assert_array_equal(
        flagged,
        np.array([False, False, True, True])
    )

    np.testing.assert_array_equal(
        final_predictions,
        np.array([0, 0, -1, -1])
    )

    assert np.isclose(
        info["proxy_youden_j"],
        1.0
    )


# ==========================================
# TEST 9: THRESHOLD FALLBACK
# ==========================================

def test_threshold_fallback():

    y_val = np.array([0, 0, 0])

    predictions = np.array([0, 0, 0])

    scores = np.array([0.1, 0.2, 0.3])

    with pytest.warns(UserWarning):

        threshold, info = select_threshold(
            y_val,
            predictions,
            scores,
            min_proxy_samples=30
        )

    assert np.isfinite(threshold)

    assert np.isclose(threshold, 0.3)

    assert info["method"] == (
        "max_reference_validation_score"
    )


# ==========================================
# TEST 10: THRESHOLD SAVE AND LOAD
# ==========================================

def test_threshold_save_load(tmp_path):

    result = {
        "threshold": 0.75,
        "method": "youden_j"
    }

    save_threshold(
        tmp_path,
        result
    )

    threshold, loaded = load_threshold(
        tmp_path
    )

    assert np.isclose(threshold, 0.75)

    assert loaded == result


# ==========================================
# TEST 11: NORMAL METRICS
# ==========================================

def test_normal_metrics():

    result = evaluate_normal(
        y_true=np.array([0, 0, 1, 1]),
        predictions=np.array([0, 1, 1, 0]),
        classes=["BENIGN", "Bot"],
        classes_=np.array([0, 1])
    )

    assert np.isclose(
        result["accuracy"],
        0.5
    )

    assert np.isclose(
        result["macro_f1"],
        0.5
    )

    assert np.isclose(
        result["weighted_f1"],
        0.5
    )

    assert np.isclose(
        result["benign_false_positive_rate"],
        0.5
    )

    assert np.isclose(
        result["attack_detection_rate"],
        0.5
    )


# ==========================================
# TEST 12: ZERO-DAY METRICS
# ==========================================

def test_zeroday_metrics():

    result = evaluate_zeroday(
        y_true=np.array([0, 1, 2, 2]),
        predictions=np.array([0, 1, 1, 0]),
        suspicious_scores=np.array([
            0.1, 0.8, 1.0, 0.2
        ]),
        threshold=0.5,
        holdout_id=2,
        classes=["BENIGN", "Bot", "DDoS"],
        classes_=np.array([0, 1])
    )

    assert np.isclose(
        result["auroc"],
        0.75
    )

    assert np.isclose(
        result["detection_rate"],
        0.5
    )

    assert np.isclose(
        result["false_alarm_rate"],
        0.5
    )

    assert np.isclose(
        result["known_macro_f1"],
        1.0
    )

    assert np.isclose(
        result["open_set_macro_f1"],
        7 / 18
    )

    assert result["destination_breakdown"] == {
        "BENIGN": 1,
        "Bot": 0,
        "SUSPICIOUS": 1
    }
