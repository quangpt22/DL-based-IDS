"""CNN on a single flow. Public predictions always use global label IDs."""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, num_classes, cfg):
        super().__init__()
        c1, c2 = cfg["channels"]
        k = cfg["kernel_size"]
        if k % 2 != 1:
            raise ValueError("kernel_size must be odd")

        def block(a, b):
            return nn.Sequential(
                nn.Conv1d(a, b, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2)
            )

        self.features = nn.Sequential(
            block(1, c1), block(c1, c2), nn.AdaptiveAvgPool1d(cfg["pool_size"])
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(c2 * cfg["pool_size"], cfg["hidden_dim"]),
            nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden_dim"], num_classes)
        )

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class CNN1DClassifier:
    def __init__(self, config, seed=0):
        self.config = dict(config)
        self.seed = seed
        device = config["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.threshold = None

    def fit(self, X_train, y_train, X_val, y_val, class_weight=None,
            *, checkpoint_dir=None, resume=False, run_id=None):
        from .train import train
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.threshold = None
        self.classes_ = np.unique(y_train)
        self.n_features = X_train.shape[1]
        if not np.isin(y_val, self.classes_).all():
            raise ValueError("Unknown validation label")
        if self.n_features < 4 or X_val.shape[1] != self.n_features:
            raise ValueError("Invalid feature dimensions")
        self.net = CNN1D(len(self.classes_), self.config).to(self.device)
        weights = (np.ones(len(self.classes_)) if class_weight is None
                   else np.asarray(class_weight)[self.classes_])
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Invalid known class weights")
        train(self, X_train, np.searchsorted(self.classes_, y_train),
              X_val, np.searchsorted(self.classes_, y_val), weights,
              checkpoint_dir=checkpoint_dir, resume=resume, run_id=run_id)
        return self

    @torch.inference_mode()
    def predict_proba(self, X):
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("Unexpected feature dimension")
        self.net.eval()
        if not len(X):
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        x = torch.as_tensor(X, dtype=torch.float32)
        return torch.cat([
            self.net(batch.to(self.device)).softmax(1).cpu()
            for batch in x.split(self.config["batch_size"])
        ]).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=self.config, seed=self.seed, classes=self.classes_.tolist(),
                        n_features=self.n_features, state=self.net.state_dict(),
                        threshold=self.threshold), path / "model.pt")

    @classmethod
    def load(cls, directory, device="cpu"):
        obj = torch.load(Path(directory) / "model.pt", map_location="cpu", weights_only=True)
        model = cls({**obj["config"], "device": device}, obj["seed"])
        model.classes_ = np.array(obj["classes"])
        model.n_features = obj["n_features"]
        model.threshold = obj["threshold"]
        model.net = CNN1D(len(model.classes_), model.config)
        model.net.load_state_dict(obj["state"])
        model.net.to(model.device).eval()
        return model
