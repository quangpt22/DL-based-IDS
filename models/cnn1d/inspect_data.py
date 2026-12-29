import numpy as np

DATASETS = {"normal": None, "zeroday_DDoS": "DDoS", "zeroday_PortScan": "PortScan",
            "zeroday_Web_Attack": "Web Attack", "zeroday_Bot": "Bot"}


def load(name):
    import data
    if hasattr(data, "load_split"):
        load_split = data.load_split
    else:
        from data.data import load_split
    held = DATASETS[name]
    d = load_split("normal") if held is None else load_split("zeroday", held)
    names = list(d["classes"])
    expected = set(range(len(names)))
    if held:
        expected.remove(names.index(held))
    if set(d["y_train"]) != expected or not set(d["y_val"]) <= expected:
        raise ValueError(f"{name}: unexpected train or validation labels")
    for split in ("train", "val"):
        x, y = d["X_" + split], d["y_" + split]
        if not len(y) or x.shape != (len(y), len(d["features"])) or not np.isfinite(x).all():
            raise ValueError(f"{name}: invalid {split} data")
    return d


if __name__ == "__main__":
    for dataset in DATASETS:
        d = load(dataset)
        print(dataset, d["X_train"].shape, d["X_val"].shape)
        for i, name in enumerate(d["classes"]):
            print(name, int((d["y_train"] == i).sum()), "weight", d["w_multi"][i])
        del d
