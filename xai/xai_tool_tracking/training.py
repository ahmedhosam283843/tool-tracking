"""Seeding, data loaders, training with early stopping, and evaluation."""
from __future__ import annotations

import copy
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .data import WindowedDataset
from .models import build_model


def seed_everything(seed: int = 72) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_tensor(X: np.ndarray) -> torch.Tensor:
    """(N, L, C) numpy -> (N, C, L) float tensor, the layout every model expects."""
    return torch.as_tensor(X, dtype=torch.float32).transpose(1, 2).contiguous()


def make_loaders(ds: WindowedDataset, batch_size: int = 64, seed: int = 72):
    def loader(X, y, shuffle):
        g = torch.Generator().manual_seed(seed)
        return DataLoader(TensorDataset(to_tensor(X), torch.as_tensor(y, dtype=torch.long)), batch_size=batch_size,
                          shuffle=shuffle, generator=g)

    return (loader(ds.X_train, ds.y_train, True), loader(ds.X_val, ds.y_val, False),
            loader(ds.X_test, ds.y_test, False))


def train_model(model: nn.Module, train_loader, val_loader, device, lr: float = 2e-3, max_epochs: int = 200,
                patience: int = 30, verbose: bool = False):
    """Adam + cross-entropy; keeps the weights with the lowest validation loss (early stopping)."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, since_best = float("inf"), copy.deepcopy(model.state_dict()), 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(max_epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)

        model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item() * len(xb)
                correct += (out.argmax(1) == yb).sum().item()
        n_val = len(val_loader.dataset)
        history["train_loss"].append(running / len(train_loader.dataset))
        history["val_loss"].append(val_loss / n_val)
        history["val_acc"].append(correct / n_val)

        if history["val_loss"][-1] < best_loss:
            best_loss, best_state, since_best = history["val_loss"][-1], copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
        if verbose and epoch % 25 == 0:
            print(f"epoch {epoch:3d}  train {history['train_loss'][-1]:.4f}  val {history['val_loss'][-1]:.4f}")
        if since_best >= patience:
            break

    model.load_state_dict(best_state)
    history["epochs"] = epoch + 1
    return model, history


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred = [], []
    for xb, yb in loader:
        y_pred.append(model(xb.to(device)).argmax(1).cpu().numpy())
        y_true.append(yb.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def report(model, loader, device, class_names) -> str:
    y_true, y_pred = predict(model, loader, device)
    return classification_report(y_true, y_pred, labels=range(len(class_names)), target_names=class_names,
                                 digits=3, zero_division=0)


def benchmark(model_names, ds: WindowedDataset, device, seed: int = 72, batch_size: int = 64, **train_kwargs):
    """Train every model on ``ds`` (re-seeding before each) and score it on the test set.

    Returns ``(results DataFrame, {name: trained model})``.
    """
    loaders = make_loaders(ds, batch_size, seed)
    rows, trained = [], {}
    for name in model_names:
        seed_everything(seed)
        model = build_model(name, ds.n_classes, ds.n_channels).to(device)
        model, hist = train_model(model, loaders[0], loaders[1], device, **train_kwargs)
        y_true, y_pred = predict(model, loaders[2], device)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro-F1": f1_score(y_true, y_pred, average="macro", labels=range(ds.n_classes), zero_division=0),
            "Weighted-F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "Params": sum(p.numel() for p in model.parameters()),
            "Epochs": hist["epochs"],
        })
        trained[name] = model
        print(f"{name:16s} acc={rows[-1]['Accuracy']:.4f}  macro-F1={rows[-1]['Macro-F1']:.4f}  "
              f"({hist['epochs']} epochs)")
    return pd.DataFrame(rows).set_index("Model"), trained
