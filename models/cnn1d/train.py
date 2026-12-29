"""Fit using only train and validation. Restore the best validation checkpoint."""
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset


def fingerprint(metadata, *arrays):
    """Bind reuse to source and array contents, not only tensor dimensions."""
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_text(encoding="utf8").encode())
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def start_run(folder, resume, identity):
    """Publish a fresh generation before writing any checkpoint or progress."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "active.json"
    if resume and marker.exists():
        active = json.loads(marker.read_text(encoding="utf8"))
        # An all-dataset run reserves every dataset before training the first.
        if active["identity"] is not None:
            if active["identity"] != identity:
                raise ValueError("Source, data or settings changed. Restart without --resume.")
            return active["run_id"]
    run_id = uuid4().hex
    tmp = marker.with_suffix(".part")
    tmp.write_text(json.dumps(dict(identity=identity, run_id=run_id)), encoding="utf8")
    tmp.replace(marker)
    return run_id


def train(model, X, y, Xv, yv, weights, *, checkpoint_dir=None, resume=False, run_id=None):
    cfg, net, device = model.config, model.net, model.device

    def loader(x, target, shuffle):
        data = TensorDataset(torch.as_tensor(x, dtype=torch.float32),
                             torch.as_tensor(target, dtype=torch.long))
        return DataLoader(data, batch_size=cfg["batch_size"], shuffle=shuffle)

    training, validation = loader(X, y, True), loader(Xv, yv, False)
    w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])

    def epoch(batches, update):
        net.train(update)
        total = torch.zeros((), device=device)
        mass = torch.zeros((), device=device)
        actual, predicted = [], []
        with torch.set_grad_enabled(update):
            for x, target in batches:
                actual.append(target)
                target = target.to(device)
                if update:
                    optimizer.zero_grad(set_to_none=True)
                logits = net(x.to(device))
                loss = criterion(logits, target)
                if update:
                    loss.backward()
                    optimizer.step()
                # PyTorch normalizes weighted CE by the sum of target weights.
                weight = w[target].sum()
                total += loss.detach() * weight
                mass += weight
                predicted.append(logits.detach().argmax(1))
        value = (total / mass).item()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite loss")
        f1 = f1_score(torch.cat(actual).numpy(), torch.cat(predicted).cpu().numpy(),
                      labels=np.arange(len(weights)), average="macro", zero_division=0)
        return value, float(f1)

    start = perf_counter()
    model.history = []
    model.best_f1 = -1
    reference = -1
    stale = 0
    folder = checkpoint_dir
    elapsed = 0.0
    signature = (cfg, int(model.seed), model.classes_.tolist(), list(X.shape))
    if folder:
        if run_id is None:
            run_id = start_run(folder, resume, fingerprint(signature, X, y, Xv, yv, weights))
        else:
            folder.mkdir(parents=True, exist_ok=True)
    if folder and resume:
        states = []
        paths = list(folder.glob("slot*.pt"))
        for path in paths:
            try:
                item = torch.load(path, map_location="cpu", weights_only=True)
                if item.get("run_id") != run_id:
                    continue
                if item["signature"] != signature:
                    raise ValueError("Incompatible checkpoint")
                states.append(item)
            except Exception as exc:
                print("Skipped invalid checkpoint", path, exc, flush=True)
        if paths and not states:
            print(f"No usable checkpoint for this run in {folder}. Starting from epoch 1.")
        if states:
            state = max(states, key=lambda s: len(s["history"]))
            net.load_state_dict(state["net"])
            optimizer.load_state_dict(state["optimizer"])
            model.history = state["history"]
            model.best_epoch, model.best_f1 = state["best_epoch"], state["best_f1"]
            best, reference, stale = state["best"], state["reference"], state["stale"]
            elapsed = state["elapsed"]
            torch.set_rng_state(state["rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
            print(f"Resume {folder.name} after epoch {len(model.history)}", flush=True)
    for i in range(len(model.history)+1, cfg["epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        start = perf_counter()
        loss, f1 = epoch(training, True)
        vl, vf = epoch(validation, False)
        model.history.append(dict(epoch=i, train_loss=loss, train_macro_f1=f1,
                                  val_loss=vl, val_macro_f1=vf))
        print(f"epoch {i}: loss={loss:.4f} val_loss={vl:.4f} val_macro_f1={vf:.5f}", flush=True)
        if vf > model.best_f1:
            model.best_f1, model.best_epoch = vf, i
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if vf > reference + cfg["min_delta"]:
            reference, stale = vf, 0
        else:
            stale += 1
        elapsed += perf_counter() - start
        if folder:
            dest = folder / f"slot{i % 2}.pt"
            tmp = dest.with_suffix(".part")
            torch.save(dict(run_id=run_id, signature=signature, net=net.state_dict(),
                            optimizer=optimizer.state_dict(), history=model.history,
                            best_epoch=model.best_epoch, best_f1=model.best_f1,
                            best=best, reference=reference, stale=stale, elapsed=elapsed,
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None), tmp)
            tmp.replace(dest)
    net.load_state_dict(best)
    net.eval()
    model.train_seconds = elapsed
