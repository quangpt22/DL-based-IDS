import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import json
import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader, TensorDataset

from data.data import load_split
from models.ae_perclass.model import Autoencoder


BASE_DIR = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config():
    with open(BASE_DIR / "config.yaml", "r") as f:
        return yaml.safe_load(f)


def train_single_ae(X_train, X_val, config, seed=0):

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Train or validation set is empty.")

    model_config = config["model"]
    train_config = config["training"]

    # Đọc số feature trực tiếp từ data
    input_dim = X_train.shape[1]

    model = Autoencoder(
        input_dim=input_dim,
        hidden_dims=model_config["hidden_dims"],
        latent_dim=model_config["latent_dim"]
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"]
    )

    train_dataset = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32)
    )

    val_dataset = TensorDataset(
        torch.as_tensor(X_val, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config["batch_size"],
        shuffle=False
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    start_time = time.perf_counter()

    for epoch in range(train_config["max_epochs"]):

        # ===== TRAINING =====
        model.train()
        train_loss = 0.0

        for (batch,) in train_loader:

            batch = batch.to(device)

            optimizer.zero_grad()

            x_hat = model(batch)
            loss = criterion(x_hat, batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch.size(0)

        train_loss /= len(train_dataset)

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for (batch,) in val_loader:

                batch = batch.to(device)

                x_hat = model(batch)
                loss = criterion(x_hat, batch)

                val_loss += loss.item() * batch.size(0)

        val_loss /= len(val_dataset)

        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise FloatingPointError("Non-finite loss detected.")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        # ===== EARLY STOPPING =====
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= train_config["patience"]:

                print("Early stopping triggered.")
                break

    # Khôi phục trọng số tốt nhất
    model.load_state_dict(best_state)
    model.eval()

    train_seconds = time.perf_counter() - start_time

    return model, history, train_seconds

def train_perclass(d, config, dataset_name, seed=0):

    # Xác định các class thực sự có trong train
    classes_ = np.unique(d["y_train"])

    models = {}
    histories = {}
    training_times = {}

    save_dir = (
        BASE_DIR
        / "artifacts"
        / dataset_name
        / f"seed{seed}"
    )

    save_dir.mkdir(parents=True, exist_ok=True)

    for class_id in classes_:

        class_id = int(class_id)
        class_name = d["classes"][class_id]

        print("\n" + "=" * 50)
        print(f"Training class: {class_name}")
        print(f"Global class ID: {class_id}")
        print("=" * 50)

        # Lọc dữ liệu theo class
        X_train_c = d["X_train"][
            d["y_train"] == class_id
        ]

        X_val_c = d["X_val"][
            d["y_val"] == class_id
        ]

        print("Train shape:", X_train_c.shape)
        print("Validation shape:", X_val_c.shape)

        # Huấn luyện Autoencoder của class
        model, history, train_seconds = train_single_ae(
            X_train_c,
            X_val_c,
            config,
            seed=seed
        )

        models[class_id] = model
        histories[class_id] = history
        training_times[class_id] = train_seconds

        # Lưu trọng số từng class trên CPU
        state_dict = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        }

        torch.save(
            state_dict,
            save_dir / f"class_{class_id}.pt"
        )

        print(f"Best val loss: {min(history['val_loss']):.6f}")
        print(f"Training time: {train_seconds:.2f}s")

    # Lưu thông tin phục vụ load model
    metadata = {
        "dataset": dataset_name,
        "seed": seed,
        "input_dim": int(d["X_train"].shape[1]),
        "classes_": classes_.tolist(),
        "class_names": [
            d["classes"][int(c)] for c in classes_
        ],
        "config": config,
        "training_times": training_times,
        "train_seconds": sum(training_times.values()),
        "histories": histories
    }

    with open(
        save_dir / "metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    return models, classes_, histories, training_times

if __name__ == "__main__":

    config = load_config()

    dataset_name = "normal"
    seed = 0

    d = load_split(dataset_name)

    print("Dataset:", dataset_name)
    print("Seed:", seed)
    print("All classes:", d["classes"])
    print("Known classes:", np.unique(d["y_train"]))

    models, classes_, histories, training_times = (
        train_perclass(
            d=d,
            config=config,
            dataset_name=dataset_name,
            seed=seed
        )
    )

    print("\n" + "=" * 50)
    print("ALL AUTOENCODERS TRAINED")
    print("=" * 50)

    for class_id in classes_:

        class_name = d["classes"][int(class_id)]

        best_loss = min(
            histories[int(class_id)]["val_loss"]
        )

        seconds = training_times[int(class_id)]

        print(
            f"{class_name:20s} | "
            f"Val Loss: {best_loss:.6f} | "
            f"Time: {seconds:.2f}s"
        )

    print("Total models:", len(models))

    print(
        f"Total training time: "
        f"{sum(training_times.values()):.2f}s"
    )