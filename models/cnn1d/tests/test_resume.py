import json
from pathlib import Path

import numpy as np
import pytest
import torch
from models.cnn1d import run_all
from models.cnn1d.tuning import fit
from models.cnn1d.tests.test_cnn import settings, synthetic

def test_interrupt(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    data = synthetic("normal")
    cfg = dict(settings()["base"], epochs=4, dropout=0.3)
    full = fit(data, cfg, 0)
    import pathlib
    replace = pathlib.Path.replace
    def stop(path, target):
        result = replace(path, target)
        if target.name=="slot0.pt":
            raise KeyboardInterrupt()
        return result
    with monkeypatch.context() as m:
        m.setattr(pathlib.Path, "replace", stop)
        try:
            fit(data, cfg, 0, tmp_path)
        except KeyboardInterrupt:
            pass
    assert len(list(tmp_path.glob("*.pt")))==2
    for corrupt in [False, True]:
        if corrupt:
            (tmp_path/"slot0.pt").write_bytes(b"broken")
            (tmp_path/"slot1.pt").write_bytes(first)
        else:
            first=(tmp_path/"slot1.pt").read_bytes()
        resumed = fit(data, cfg, 0, tmp_path, resume=True)
        assert resumed.history==full.history
        np.testing.assert_allclose(resumed.predict_proba(data["X_val"]),full.predict_proba(data["X_val"]))


def test_fresh_run_ignores_completed_checkpoints(tmp_path, monkeypatch):
    data = synthetic("normal")
    cfg = dict(settings(), grid=[{}], seeds=[0])
    monkeypatch.setattr(run_all, "load", lambda name: data)
    monkeypatch.setattr(run_all, "plot", lambda model, path: path.touch())
    run_all.run_dataset("normal", cfg, tmp_path)
    for phase in ("trial0", "seed0"):
        assert (tmp_path / "checkpoints" / "normal" / phase / "slot0.pt").exists()

    # Same shape, classes, seed and config, different examples.
    data["X_train"] *= -1
    steps = []
    original_step = torch.optim.AdamW.step

    def count_step(self, *args, **kwargs):
        steps.append(1)
        return original_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", count_step)
    rows = run_all.run_dataset("normal", cfg, tmp_path)
    # One batch per epoch for both the tuning trial and the final seed.
    assert len(steps) == 2 * cfg["base"]["epochs"]
    assert rows[0]["history"] == fit(data, cfg["base"], 0).history


def interrupt_epoch_one(monkeypatch, phase, action):
    original = Path.replace

    def stop(path, target):
        result = original(path, target)
        if target.parent.name == phase and target.name == "slot1.pt":
            raise KeyboardInterrupt()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            action()


def test_older_longer_slot_is_ignored(tmp_path, monkeypatch):
    data = synthetic("normal")
    cfg = dict(settings()["base"], epochs=4, patience=6)
    fit(data, cfg, 0, tmp_path)
    data["X_train"] *= -1
    clean = fit(data, cfg, 0)
    interrupt_epoch_one(monkeypatch, tmp_path.name, lambda: fit(data, cfg, 0, tmp_path))
    resumed = fit(data, cfg, 0, tmp_path, resume=True)
    assert resumed.history == clean.history
    np.testing.assert_array_equal(resumed.predict_proba(data["X_val"]),
                                  clean.predict_proba(data["X_val"]))


@pytest.mark.parametrize("phase", ["trial0", "trial1", "seed0"])
def test_resume_after_fresh_pipeline_interrupt(tmp_path, monkeypatch, phase):
    data = synthetic("normal")
    cfg = dict(settings(), seeds=[0])
    monkeypatch.setattr(run_all, "load", lambda name: data)
    monkeypatch.setattr(run_all, "plot", lambda model, path: path.touch())

    def run(resume=False):
        return run_all.run_dataset("normal", cfg, tmp_path, resume=resume)[0]

    old = run()
    # Same inputs deliberately: fingerprints alone cannot separate fresh runs.
    interrupt_epoch_one(monkeypatch, phase, run)
    active = json.loads((tmp_path / "checkpoints/normal/active.json").read_text())
    row = run(True)
    assert old["run_id"] != row["run_id"] == active["run_id"]
    for file in ("results/normal/tuning.json", "artifacts/normal/tuning_progress.json",
                 "results/normal/seed0.json"):
        assert json.loads((tmp_path / file).read_text())["run_id"] == row["run_id"]
    assert run(True) == row


def test_resume_checks_data_and_source(tmp_path, monkeypatch):
    data = synthetic("normal")
    cfg = dict(settings(), seeds=[0], grid=[{}])
    monkeypatch.setattr(run_all, "load", lambda name: data)
    monkeypatch.setattr(run_all, "plot", lambda model, path: path.touch())

    def run():
        return run_all.run_dataset("normal", cfg, tmp_path, resume=True)[0]

    old = run()
    data["X_test"] *= -1
    new = run()
    assert new["test_id"] != old["test_id"]
    assert new["history"] == old["history"]
    with monkeypatch.context() as patch:
        patch.setattr(run_all, "fingerprint", lambda *args: "modified-source")
        with pytest.raises(ValueError, match="without --resume"):
            run()
    data["X_train"] *= -1
    with pytest.raises(ValueError, match="without --resume"):
        run()


@pytest.mark.filterwarnings("ignore:Sparse validation proxy")
def test_interrupted_group_invalidates_unvisited_datasets(tmp_path, monkeypatch):
    cfg = dict(settings(), seeds=[0], grid=[{}])
    names = ["normal", "zeroday_Bot"]
    monkeypatch.setattr(run_all, "load", lambda n: synthetic(n, run_all.DATASETS[n]))
    monkeypatch.setattr(run_all, "plot", lambda model, path: path.touch())

    def group(resume=False):
        return run_all.run_group(names, cfg, tmp_path, resume=resume)

    first = group()
    interrupt_epoch_one(monkeypatch, "trial0", group)
    second = group(True)
    assert all(a[0]["run_id"] != b[0]["run_id"] for a, b in zip(first, second))
    assert group(True) == second
