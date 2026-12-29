from .model import CNN1DClassifier


def fit(data, cfg, seed, folder=None, *, resume=False):
    model = CNN1DClassifier(cfg, seed)
    return model.fit(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"], data["w_multi"],
        checkpoint_dir=folder, resume=resume,
    )


def tune(data, settings, completed=None, checkpoint=None, directory=None, *, resume=False):
    trials = list(completed or [])
    for override in settings["grid"][len(trials):]:
        cfg = {**settings["base"], **override}
        print("Tuning", override, flush=True)
        folder = directory / f"trial{len(trials)}" if directory else None
        model = fit(data, cfg, settings["tuning_seed"], folder, resume=resume)
        trials.append(dict(config=cfg, val_macro_f1=model.best_f1,
                           epoch=model.best_epoch, seed=model.seed))
        if checkpoint:
            checkpoint(trials)
        del model
    return max(trials, key=lambda row: row["val_macro_f1"])["config"], trials

