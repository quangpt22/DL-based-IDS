"""data.py - CIC-IDS2017 preprocessing and loading.

Build the files once (needs the raw CSVs in ./data/raw):   python data.py
Load them from anywhere:   from data import load_split
                           d = load_split("normal")              # or ("zeroday", "DDoS"), ("benign_only")

Output goes to <folder of this file>/processed_v1/<dataset>/data.npz. Override the folders with the env
vars CICIDS_RAW_DIR / CICIDS_OUT_DIR. If any constant below changes, write to a new folder (processed_v2).
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
RAW_DIR = Path(os.environ.get("CICIDS_RAW_DIR", HERE / "data" / "raw"))
OUT_DIR = Path(os.environ.get("CICIDS_OUT_DIR", HERE / "processed_v1"))

SEED = 42
MIN_CLASS_COUNT = 100                  # classes with fewer rows are dropped
MERGE_WEB_ATTACKS = True               # merge the 3 web attack types into one class
MAX_PER_CLASS = 40_000                 # subsample cap per class (smaller classes kept completely)
DROP_DEST_PORT = False
SPLIT_FRACS = (0.70, 0.15, 0.15)       # train / val / test
SKEW_THRESHOLD = 2.0                   # |skew| above this -> log transform before standardising
ZERODAY_HOLDOUTS = ["DDoS", "PortScan", "Web Attack", "Bot"]
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "SimillarHTTP"]


# ------------------------------- cleaning -------------------------------
def features_of(d):
    return [c for c in d.columns if c != "Label" and c not in ID_COLS]


def load_raw(raw_dir):
    """Read and merge all CSVs: clean headers, features as float32."""
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {Path(raw_dir).resolve()} (set CICIDS_RAW_DIR)")
    frames = []
    for f in files:
        d = pd.read_csv(f, encoding="latin-1", low_memory=False)
        d.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in d.columns]
        feats = features_of(d)
        d[feats] = d[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def preprocess(raw_dir=RAW_DIR):
    """Raw CSVs -> one clean, subsampled table. Returns (table, feature names, class names)."""
    df = load_raw(raw_dir)
    print(f"loaded {len(df):,} rows")

    # inf / NaN rows and exact duplicates
    feats = features_of(df)
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feats).drop_duplicates(subset=feats + ["Label"]).reset_index(drop=True)
    print(f"after removing inf/NaN/duplicates: {len(df):,} rows")

    # identifier columns, optional destination port, exact copies (x.1), constant columns
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    if DROP_DEST_PORT and "Destination Port" in df.columns:
        df = df.drop(columns="Destination Port")
    copies = [c for c in df.columns if c.endswith(".1") and c[:-2] in df.columns and df[c].equals(df[c[:-2]])]
    df = df.drop(columns=copies)
    feats = features_of(df)
    constant = [c for c in feats if df[c].max() == df[c].min()]
    df = df.drop(columns=constant)
    print(f"dropped copy columns {copies} and constant columns {constant}")

    # labels: fix text (garbled dash), optionally merge web attacks, drop tiny classes
    df["Label"] = df["Label"].map(lambda s: re.sub(r"[^\x20-\x7e]", "-", re.sub(r"\s+", " ", str(s)).strip()))
    if MERGE_WEB_ATTACKS:
        df["Label"] = df["Label"].where(~df["Label"].str.lower().str.startswith("web attack"), "Web Attack")
    counts = df["Label"].value_counts()
    print("dropping classes with too few rows:", counts[counts < MIN_CLASS_COUNT].index.tolist())
    df = df[df["Label"].isin(counts[counts >= MIN_CLASS_COUNT].index)].reset_index(drop=True)
    classes = ["BENIGN"] + sorted(c for c in df["Label"].unique() if c != "BENIGN")

    # stratified cap: classes above MAX_PER_CLASS are randomly cut down, smaller ones kept
    df = pd.concat([g if len(g) <= MAX_PER_CLASS else g.sample(n=MAX_PER_CLASS, random_state=SEED)
                    for _, g in df.groupby("Label")]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"final table: {len(df):,} rows, {len(features_of(df))} features\n{df['Label'].value_counts().to_string()}")
    return df, features_of(df), classes


# --------------------------- split, scale, weights ---------------------------
def make_split(d, mode="normal", holdout=None, seed=SEED):
    """mode: 'normal' | 'zeroday' (holdout class only in test) | 'benign_only' (train/val benign only)."""
    f_tr, f_va, f_te = SPLIT_FRACS
    unseen = d.iloc[0:0]
    known = d
    if mode == "zeroday":
        known, unseen = d[d["Label"] != holdout], d[d["Label"] == holdout]
    tr, rest = train_test_split(known, train_size=f_tr, stratify=known["Label"], random_state=seed)
    va, te = train_test_split(rest, train_size=f_va / (f_va + f_te), stratify=rest["Label"], random_state=seed)
    if mode == "zeroday":
        te = pd.concat([te, unseen]).sample(frac=1, random_state=seed)
    if mode == "benign_only":
        tr, va = tr[tr["Label"] == "BENIGN"], va[va["Label"] == "BENIGN"]
    return tr, va, te


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def fit_scaler(train_df, features):
    """Fit on TRAIN only: log-transform skewed features, then standardise."""
    skew = train_df[features].skew().fillna(0).abs()
    log_idx = np.array([i for i, c in enumerate(features) if skew[c] > SKEW_THRESHOLD], dtype=int)
    A = train_df[features].to_numpy("float64")
    A[:, log_idx] = signed_log1p(A[:, log_idx])
    std = A.std(axis=0)
    std[std == 0] = 1.0
    return {"features": list(features), "log_idx": log_idx, "mean": A.mean(axis=0), "std": std}


def scale(d, sc):
    A = d[sc["features"]].to_numpy("float64")
    A[:, sc["log_idx"]] = signed_log1p(A[:, sc["log_idx"]])
    return ((A - sc["mean"]) / sc["std"]).astype("float32")


def class_weights(y, n_classes):
    """N / (K_present * count_c); classes absent from y get weight 0."""
    counts = np.bincount(y, minlength=n_classes)
    w = np.zeros(n_classes)
    w[counts > 0] = len(y) / ((counts > 0).sum() * counts[counts > 0])
    return w


def oversample(X, y, target_frac=0.1, seed=SEED):
    """Optional, TRAIN only: repeat rows of small classes up to target_frac * largest class."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    target = int(target_frac * counts.max())
    extra = [rng.choice(np.flatnonzero(y == c), target - n) for c, n in enumerate(counts) if 0 < n < target]
    idx = rng.permutation(np.concatenate([np.arange(len(y))] + extra))
    return X[idx], y[idx]


# ------------------------------- build and load -------------------------------
def dataset_name(mode, holdout=None):
    return mode if not holdout else f"{mode}_{holdout.replace(' ', '_')}"


def build_all(raw_dir=RAW_DIR, out_dir=OUT_DIR):
    """Run everything and write normal, benign_only and zeroday_* datasets to out_dir."""
    out_dir = Path(out_dir)
    df, features, classes = preprocess(raw_dir)
    label_id = {c: i for i, c in enumerate(classes)}
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"classes": classes}, open(out_dir / "label_map.json", "w"), indent=1)
    json.dump({"features": features}, open(out_dir / "features.json", "w"), indent=1)

    jobs = [("normal", None), ("benign_only", None)] + [("zeroday", h) for h in ZERODAY_HOLDOUTS if h in classes]
    for mode, holdout in jobs:
        parts = make_split(df, mode, holdout)
        sc = fit_scaler(parts[0], features)
        arrays = {}
        for name, part in zip(("train", "val", "test"), parts):
            arrays[f"X_{name}"] = scale(part, sc)
            arrays[f"y_{name}"] = part["Label"].map(label_id).to_numpy(np.int64)
            arrays[f"yb_{name}"] = (part["Label"] != "BENIGN").to_numpy(np.int8)
        arrays["w_multi"] = class_weights(arrays["y_train"], len(classes))
        arrays["w_bin"] = class_weights(arrays["yb_train"], 2)
        folder = out_dir / dataset_name(mode, holdout)
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "data.npz", **arrays)
        json.dump({"features": sc["features"], "log_idx": sc["log_idx"].tolist(),
                   "mean": sc["mean"].tolist(), "std": sc["std"].tolist()}, open(folder / "scaler.json", "w"))
        print(f"saved {folder.name}: train={len(arrays['y_train']):,} val={len(arrays['y_val']):,} "
              f"test={len(arrays['y_test']):,}")


def load_split(mode, holdout=None, out_dir=OUT_DIR):
    """Load one saved dataset as a dict: X_/y_/yb_ for train/val/test, w_multi, w_bin, classes, features."""
    out_dir = Path(out_dir)
    path = out_dir / dataset_name(mode, holdout) / "data.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Get the processed files from the data owner "
                                f"or build them with `python data.py`.")
    data = dict(np.load(path))
    data["classes"] = json.load(open(out_dir / "label_map.json"))["classes"]
    data["features"] = json.load(open(out_dir / "features.json"))["features"]
    return data


if __name__ == "__main__":
    build_all()