"""Run from the repository root with python -m models.cnn1d.run_all."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from .evaluate import calibrate, normal, zeroday
from .inspect_data import DATASETS, load
from .tuning import fit, tune

ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def plot(model, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [row["epoch"] for row in model.history]
    for ax, key, title in zip(axes, ["loss", "macro_f1"], ["Weighted loss", "Macro-F1"]):
        for split, color in [("train", "#245098"), ("val", "#ce6024")]:
            ax.plot(epochs, [r[split + "_" + key] for r in model.history],
                    label=split, color=color, marker="." if len(epochs) == 1 else None)
        ax.axvline(model.best_epoch, ls="--", color="#69817f", label="best validation F1")
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_dataset(name, settings, root=ROOT, resume=False, validation_only=False):
    print("Dataset", name, flush=True)
    d = load(name)
    held = DATASETS[name]
    names = list(d["classes"])
    out = root / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    tuning = out / "tuning.json"
    if resume and tuning.exists():
        record = json.loads(tuning.read_text(encoding="utf8"))
        if record["settings"] != settings:
            raise ValueError("Settings changed. Run again without --resume")
        cfg = record["selected"]
    else:
        progress = root / "artifacts" / name / "tuning_progress.json"
        progress.parent.mkdir(parents=True, exist_ok=True)
        completed = []
        if resume and progress.exists():
            saved = json.loads(progress.read_text(encoding="utf8"))
            if saved["settings"] != settings:
                raise ValueError("Tuning settings changed. Run without --resume")
            completed = saved["trials"]

        def save_progress(trials):
            write_json(progress, dict(settings=settings, trials=trials))

        cfg, trials = tune(d, settings, completed, save_progress,
                           root / "checkpoints" / name, resume=resume)
        write_json(tuning, dict(settings=settings, selected=cfg, trials=trials))
    if validation_only:
        return []
    rows = []
    for seed in settings["seeds"]:
        prefix = f"seed{seed}"
        path = out / (prefix + ".json")
        artifacts = root / "artifacts" / name / prefix
        cm_file = out / f"confusion_matrix_{prefix}.csv"
        chart = out / f"training_{prefix}.png"
        if resume and all(f.exists() for f in [path, cm_file, chart, artifacts / "model.pt"]):
            row = json.loads(path.read_text(encoding="utf8"))
            if row["config"] == cfg and row["seed"] == seed and row["dataset"] == name:
                rows.append(row)
                continue
        print(name, prefix, flush=True)
        model = fit(d, cfg, seed, root / "checkpoints" / name / prefix, resume=resume)
        calibration = None
        if held:
            model.threshold, calibration = calibrate(
                d["y_val"], model.predict_proba(d["X_val"]), model.classes_, cfg)
        y = d["y_test"]
        if set(y) != set(range(len(names))):
            raise ValueError("Expected all global classes in final test")
        if held:
            metrics, cm, labels = zeroday(y, model.predict_proba(d["X_test"]),
                                          model.classes_, names, held, model.threshold)
        else:
            metrics, cm, labels = normal(y, model.predict(d["X_test"]), names)
        model.save(artifacts)
        plot(model, chart)
        with cm_file.open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual / predicted", *labels])
            for label, counts in zip(labels, cm):
                writer.writerow([label, *counts])
        row = dict(dataset=name, seed=seed, threshold=model.threshold,
                   calibration=calibration, config=cfg, train_seconds=model.train_seconds,
                   best_epoch=model.best_epoch, val_macro_f1=model.best_f1,
                   known_ids=model.classes_.tolist(), classes=names,
                   features=list(d["features"]), device=str(model.device),
                   history=model.history, confusion_matrix=cm.tolist(),
                   confusion_labels=labels, **metrics)
        write_json(path, row)
        rows.append(row)
        del model
    return rows


def summarize(groups, path):
    rows = []
    for group in groups:
        if not group:
            continue
        row = dict(dataset=group[0]["dataset"], n_seeds=len(group))
        for key, value in group[0].items():
            if key == "seed" or not isinstance(value, (float, int)):
                continue
            values = [r[key] for r in group]
            row[key + "_mean"] = mean(values)
            row[key + "_std"] = stdev(values) if len(values) > 1 else ""
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    torch.set_num_threads(cfg["cpu_threads"])
    names = [args.dataset] if args.dataset else DATASETS
    groups = [run_dataset(name, cfg, resume=args.resume, validation_only=args.validation_only)
              for name in names]
    if not args.validation_only:
        filename = f"summary_{args.dataset}.csv" if args.dataset else "summary.csv"
        summarize(groups, ROOT / "results" / filename)


if __name__ == "__main__":
    main()

