import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from models.cnn1d import run_all as runner
from models.cnn1d.evaluate import calibrate, normal, zeroday
from models.cnn1d.model import CNN1DClassifier

torch.set_num_threads(1)


def settings():
    cfg = yaml.safe_load((runner.ROOT / "config.yaml").read_text(encoding="utf8"))
    cfg["base"].update(channels=[4, 8], hidden_dim=16, batch_size=64, epochs=2,
                       device="cpu", dropout=0.0, learning_rate=0.01)
    cfg["grid"] = [{}, {"kernel_size": 5}]
    return cfg


def synthetic(mode, held=None):
    rng = np.random.default_rng(10)
    names = ["BENIGN", "Bot", "DDoS", "PortScan", "Web Attack"]
    ids = np.arange(len(names))
    known = np.delete(ids, names.index(held)) if held else ids
    d = dict(classes=names, features=[str(i) for i in range(17)],
             w_multi=np.isin(ids, known).astype(float))
    for split in ("train", "val", "test"):
        y = np.repeat(ids if split == "test" else known, 8)
        d["y_" + split] = y
        d["X_" + split] = rng.normal(y[:, None], 0.1, (len(y), 17)).astype("f")
    return d


@pytest.mark.parametrize("width", [65, 70, 71, 78])
def test_predictions(width, tmp_path):
    x = np.random.default_rng(7).normal(size=(16, width)).astype("f")
    y = np.tile([0, 1, 3, 4], 4)
    cfg = settings()["base"]
    def fit():
        return CNN1DClassifier(cfg).fit(x, y, x, y, [1, 1, 0, 1, 1])
    model = fit()
    p = model.predict_proba(x)
    assert p.shape == (16, 4)
    np.testing.assert_array_equal(model.classes_, [0, 1, 3, 4])
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(model.predict(x), model.classes_[p.argmax(1)])
    np.testing.assert_allclose(fit().predict_proba(x), p)
    model.threshold = 0.2
    model.save(tmp_path)
    loaded = CNN1DClassifier.load(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(x), p)
    assert loaded.threshold == 0.2


def test_overfit():
    cfg = dict(settings()["base"], epochs=60, patience=30)
    y = np.repeat([0, 3], 16)
    x = np.tile((y - 1)[:, None], (1, 32)).astype("f")
    model = CNN1DClassifier(cfg).fit(x, y, x, y)
    np.testing.assert_array_equal(model.predict(x), y)


def test_calibration():
    cfg = dict(settings()["base"], min_proxy_samples=2)
    p = np.array([[.99, .01], [.9, .1], [.6, .4], [.6, .4]])
    ids = np.array([0, 2])
    t, meta = calibrate(np.array([0, 0, 2, 2]), p, ids, cfg)
    assert t == pytest.approx(.1) and meta["j"] == 1
    with pytest.warns(UserWarning):
        t, meta = calibrate(np.zeros(4), p, ids, cfg)
    assert meta["method"] == "fallback_fpr" and np.isfinite(t)


def test_metrics():
    y = np.array([0, 1, 2, 2])
    names = ["BENIGN", "Bot", "DDoS"]
    p = np.array([[.9, .1], [.51, .49], [.1, .9], [.4, .6]])
    metrics, cm, _ = zeroday(y, p, np.array([0, 2]), names, "Bot", .25)
    assert metrics["auroc"] == metrics["known_macro_f1"] == metrics["detection_rate"] == 1
    assert metrics["false_alarm_rate"] == pytest.approx(1/3)
    assert cm[-1, -1] == 1 and metrics["destination_breakdown"]["SUSPICIOUS"] == 1
    metrics, _, _ = normal(y, np.array([1, 0, 1, 2]), names)
    assert metrics["attack_detection_rate"] == pytest.approx(2/3)
    assert metrics["benign_false_positive_rate"] == 1


@pytest.mark.filterwarnings("ignore:Sparse validation proxy")
def test_pipeline(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "data", SimpleNamespace(load_split=synthetic))
    cfg = settings()
    groups = [runner.run_dataset(name, cfg, tmp_path) for name in runner.DATASETS]
    out = tmp_path / "results"
    runner.summarize(groups, out / "summary.csv")
    assert len((out / "summary.csv").read_text().splitlines()) == 6
    assert len(list(out.glob("*/seed*.json"))) == 15
    assert len(list(out.glob("*/*.png"))) == len(list(out.glob("*/*.csv"))) == 15
    for f in out.glob("*/seed*.json"):
        row = json.loads(f.read_text())
        assert (row["threshold"] is None) == (row["dataset"] == "normal")
    assert runner.run_dataset("normal", cfg, tmp_path, resume=True) == groups[0]

