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
        resumed=fit(data, cfg, 0, tmp_path)
        assert resumed.history==full.history
        np.testing.assert_allclose(resumed.predict_proba(data["X_val"]),full.predict_proba(data["X_val"]))
