import json
from pathlib import Path
import numpy as np


class MLPClassifier:
    def __init__(self, config: dict):
        self.config = dict(config)
        self.hidden_dims = list(self.config.get("hidden_dims", [128, 64]))
        self.lr = float(self.config.get("lr", 1e-3))
        self.batch_size = int(self.config.get("batch_size", 256))
        self.epochs = int(self.config.get("epochs", 100))
        self.patience = int(self.config.get("patience", 7))
        self.weight_decay = float(self.config.get("weight_decay", 1e-4))
        self.seed = int(self.config.get("seed", 0))
        self.beta1 = float(self.config.get("beta1", 0.9))
        self.beta2 = float(self.config.get("beta2", 0.999))
        self.eps = float(self.config.get("eps", 1e-8))
        self.eval_batch_size = int(self.config.get("eval_batch_size", 4096))

        dtype_cfg = self.config.get("dtype", "float64")
        if isinstance(dtype_cfg, np.dtype):
            self.dtype = dtype_cfg
        elif isinstance(dtype_cfg, type) and issubclass(dtype_cfg, np.floating):
            self.dtype = np.dtype(dtype_cfg)
        else:
            dtype_str = str(dtype_cfg).lower()
            if dtype_str in ("float32", "fp32"):
                self.dtype = np.dtype(np.float32)
            elif dtype_str in ("float64", "fp64"):
                self.dtype = np.dtype(np.float64)
            else:
                raise ValueError(f"Unsupported dtype: {dtype_cfg!r}")

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.patience < 0:
            raise ValueError(f"patience must be >= 0, got {self.patience}")
        if self.eval_batch_size <= 0:
            raise ValueError(f"eval_batch_size must be > 0, got {self.eval_batch_size}")

        self.classes_ = None
        self.params = {}
        self.history_ = {"train_loss": [], "val_loss": []}

    @staticmethod
    def _relu(z):
        return np.maximum(0.0, z)

    def _relu_grad(self, z):
        return (z > 0.0).astype(self.dtype)

    @staticmethod
    def _softmax(logits):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def _init_params(self, in_dim: int, out_dim: int, rng: np.random.Generator):
        dims = [in_dim] + self.hidden_dims + [out_dim]
        self.params = {}
        for i in range(len(dims) - 1):
            std = np.sqrt(2.0 / dims[i])
            self.params[f"W{i}"] = rng.normal(0.0, std, size=(dims[i], dims[i + 1])).astype(self.dtype)
            self.params[f"b{i}"] = np.zeros((1, dims[i + 1]), dtype=self.dtype)

    def _num_layers(self) -> int:
        return len(self.hidden_dims) + 1

    def _forward(self, X: np.ndarray):
        if not self.params:
            raise RuntimeError("Model parameters are not initialized; call fit() or load() first.")
        X = np.asarray(X, dtype=self.dtype)
        L = self._num_layers()
        cache = {"A0": X}
        A = X
        for i in range(L - 1):
            Z = A @ self.params[f"W{i}"] + self.params[f"b{i}"]
            A = self._relu(Z)
            cache[f"Z{i+1}"] = Z
            cache[f"A{i+1}"] = A
        ZL = A @ self.params[f"W{L-1}"] + self.params[f"b{L-1}"]
        probs = self._softmax(ZL)
        cache[f"Z{L}"] = ZL
        cache[f"A{L}"] = probs
        return probs, cache

    def _forward_chunked(self, X: np.ndarray, return_logits: bool = False):
        X = np.asarray(X, dtype=self.dtype)
        n = X.shape[0]
        if n <= self.eval_batch_size:
            probs, cache = self._forward(X)
            return cache[f"Z{self._num_layers()}"] if return_logits else probs

        parts = []
        L = self._num_layers()
        for start in range(0, n, self.eval_batch_size):
            probs, cache = self._forward(X[start : start + self.eval_batch_size])
            parts.append(cache[f"Z{L}"] if return_logits else probs)
        return np.vstack(parts)

    def _compute_loss(self, probs: np.ndarray, y_idx: np.ndarray, sample_weights: np.ndarray):
        n = probs.shape[0]
        eps_clip = 1e-15 if self.dtype == np.float64 else 1e-7
        p_true = np.clip(probs[np.arange(n), y_idx], eps_clip, 1.0)
        denom = np.sum(sample_weights)
        ce = -np.sum(sample_weights * np.log(p_true)) / (denom if denom > 0 else 1.0)

        l2 = 0.0
        if self.weight_decay > 0:
            for i in range(self._num_layers()):
                W = self.params[f"W{i}"]
                l2 += np.sum(W * W)
            l2 = 0.5 * self.weight_decay * l2
        return float(ce + l2)

    def _backward(self, cache: dict, y_idx: np.ndarray, sample_weights: np.ndarray):
        L = self._num_layers()
        n = y_idx.shape[0]
        probs = cache[f"A{L}"]
        denom = np.sum(sample_weights)
        denom = denom if denom > 0 else 1.0

        dZ = probs.copy()
        dZ[np.arange(n), y_idx] -= 1.0
        dZ *= (sample_weights[:, None] / denom)

        grads = {}
        for i in reversed(range(L)):
            A_prev = cache[f"A{i}"]
            W = self.params[f"W{i}"]
            grads[f"W{i}"] = A_prev.T @ dZ + self.weight_decay * W
            grads[f"b{i}"] = np.sum(dZ, axis=0, keepdims=True)
            if i > 0:
                dA_prev = dZ @ W.T
                dZ = dA_prev * self._relu_grad(cache[f"Z{i}"])
        return grads

    def _init_adam(self):
        m = {k: np.zeros_like(v, dtype=self.dtype) for k, v in self.params.items()}
        v = {k: np.zeros_like(v, dtype=self.dtype) for k, v in self.params.items()}
        return m, v

    def _adam_step(self, grads, m, v, t: int):
        b1_corr = 1.0 - (self.beta1 ** t)
        b2_corr = 1.0 - (self.beta2 ** t)
        for k in self.params:
            g = grads[k]
            m[k] = self.beta1 * m[k] + (1.0 - self.beta1) * g
            v[k] = self.beta2 * v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = m[k] / b1_corr
            v_hat = v[k] / b2_corr
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def _resolve_class_weights(self, class_weight) -> np.ndarray:
        n_classes = len(self.classes_)
        if class_weight is None:
            return np.ones(n_classes, dtype=self.dtype)
        if isinstance(class_weight, dict):
            return np.array([float(class_weight.get(int(c), 1.0)) for c in self.classes_], dtype=self.dtype)

        cw_arr = np.asarray(class_weight, dtype=self.dtype)
        if cw_arr.ndim != 1:
            raise ValueError(f"class_weight array must be 1D, got shape {cw_arr.shape}")
        max_cls = int(np.max(self.classes_))
        if cw_arr.shape[0] > max_cls:
            return cw_arr[self.classes_]
        if cw_arr.shape[0] == n_classes:
            return cw_arr
        raise ValueError(
            f"class_weight length ({cw_arr.shape[0]}) cannot cover classes_ up to {max_cls}"
        )

    def fit(self, X_train, y_train, X_val, y_val, class_weight=None):
        rng = np.random.default_rng(self.seed)
        X_train = np.asarray(X_train, dtype=self.dtype)
        y_train = np.asarray(y_train, dtype=np.int64)
        X_val = np.asarray(X_val, dtype=self.dtype)
        y_val = np.asarray(y_val, dtype=np.int64)

        self.classes_ = np.unique(y_train)
        y_tr_idx = np.searchsorted(self.classes_, y_train)
        y_va_idx = np.searchsorted(self.classes_, y_val)

        w_known = self._resolve_class_weights(class_weight)
        sw_val = w_known[y_va_idx]

        self._init_params(X_train.shape[1], len(self.classes_), rng)
        m, v = self._init_adam()

        best_val_loss = np.inf
        best_params = None
        wait = 0
        t = 0
        n_train = X_train.shape[0]
        self.history_ = {"train_loss": [], "val_loss": []}

        for _epoch in range(self.epochs):
            perm = rng.permutation(n_train)
            batch_losses = []
            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                Xb = X_train[idx]
                yb = y_tr_idx[idx]
                swb = w_known[yb]

                probs, cache = self._forward(Xb)
                loss = self._compute_loss(probs, yb, swb)
                grads = self._backward(cache, yb, swb)

                t += 1
                self._adam_step(grads, m, v, t)
                batch_losses.append(loss)

            train_loss = float(np.mean(batch_losses))
            val_probs = self._forward_chunked(X_val, return_logits=False)
            val_loss = self._compute_loss(val_probs, y_va_idx, sw_val)

            self.history_["train_loss"].append(train_loss)
            self.history_["val_loss"].append(val_loss)

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_params = {k: val.copy() for k, val in self.params.items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_params is not None:
            self.params = best_params
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        return self._forward_chunked(X, return_logits=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward_chunked(X, return_logits=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model classes_ are not set; call fit() or load() first.")
        pred_idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[pred_idx]

    def suspicious_score(self, X: np.ndarray, method: str = "max_prob") -> np.ndarray:
        if method == "energy":
            logits = self.predict_logits(X)
            m = np.max(logits, axis=1, keepdims=True)
            return -(m.squeeze(1) + np.log(np.sum(np.exp(logits - m), axis=1)))
        if method == "max_prob":
            return 1.0 - np.max(self.predict_proba(X), axis=1)
        raise ValueError(f"Unsupported suspicious_score method: {method!r}")

    def save(self, directory: str | Path):
        if self.classes_ is None:
            raise RuntimeError("Cannot save model before fit() sets classes_.")
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "weights.npz", **self.params)
        meta = {
            "config": self.config,
            "classes_": self.classes_.tolist(),
            "history_": self.history_,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "MLPClassifier":
        d = Path(directory)
        meta_path = d / "meta.json"
        weights_path = d / "weights.npz"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing meta.json in {d}")
        if not weights_path.exists():
            raise FileNotFoundError(f"Missing weights.npz in {d}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model = cls(meta["config"])
        model.classes_ = np.array(meta["classes_"], dtype=np.int64)
        model.history_ = meta.get("history_", {"train_loss": [], "val_loss": []})
        with np.load(weights_path) as data:
            model.params = {k: np.array(data[k], copy=True) for k in data.files}
        if not model.params:
            raise ValueError(f"No weight arrays found in {weights_path}")
        return model