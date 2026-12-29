import numpy as np
import torch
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
    from models.cnn1d import run_all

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
