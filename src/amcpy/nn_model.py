"""Train and persist an AMC classifier together with its preprocessing contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import uuid

import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.preprocessing import StandardScaler
from torch import nn

from amcpy.config import Config
from amcpy.dataset import FeatureDataset
from amcpy.preprocessing import PreparedData, select_features


class AMCClassifier(nn.Module):
    """Fully connected classifier returning logits for CrossEntropyLoss."""

    def __init__(
        self, n_features: int, n_classes: int, hl1: int = 26, hl2: int = 29,
        hl3: int = 30, dropout: float = 0.4, activation: str = "relu",
    ) -> None:
        super().__init__()
        activations = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")
        self.architecture = {
            "n_features": n_features, "n_classes": n_classes, "hl1": hl1,
            "hl2": hl2, "hl3": hl3, "dropout": dropout, "activation": activation,
        }
        layers = []
        for inputs, outputs in zip((n_features, hl1, hl2), (hl1, hl2, hl3)):
            layers.extend([
                nn.Linear(inputs, outputs), nn.BatchNorm1d(outputs),
                activations[activation](), nn.Dropout(dropout),
            ])
        layers.append(nn.Linear(hl3, n_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _to_tensor(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


@dataclass
class ModelArtifact:
    model: AMCClassifier
    scaler: StandardScaler
    feature_ids: tuple[int, ...]
    classes: tuple[str, ...]
    dataset_id: str
    train_ids: list[str]
    test_ids: list[str]
    min_snr_db: float | None

    def prepare(self, dataset: FeatureDataset) -> PreparedData:
        """Restore the exact saved split; never fit preprocessing during evaluation."""
        if dataset.dataset_id != self.dataset_id or dataset.classes != self.classes:
            raise ValueError("Model dataset does not match the feature cache; use the original dataset or retrain")
        select_features(dataset, self.feature_ids)
        rows = {sample_id: index for index, sample_id in enumerate(dataset.sample_ids)}
        if len(rows) != len(dataset.sample_ids):
            raise ValueError("Dataset sample IDs must be unique")
        try:
            train = np.array([rows[sample_id] for sample_id in self.train_ids], dtype=np.int64)
            test = np.array([rows[sample_id] for sample_id in self.test_ids], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("Saved split references missing dataset samples") from exc
        if not len(train) or not len(test):
            raise ValueError("Saved train and test splits must be nonempty")
        if set(dataset.groups[train]) & set(dataset.groups[test]):
            raise ValueError("Saved split contains overlapping frame groups")
        return PreparedData(dataset, self.feature_ids, train, test, self.scaler)


def save_model(
    model: AMCClassifier, model_id: str, prepared: PreparedData, cfg: Config,
    min_snr_db: float | None,
) -> None:
    """Save tensors and plain metadata, avoiding pickled project/scaler objects."""
    cfg.paths.ensure_dirs()
    scaler = prepared.scaler
    dataset = prepared.dataset
    checkpoint = {
        "version": 1,
        "model_id": model_id,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "architecture": model.architecture,
        "feature_ids": list(prepared.feature_ids),
        "classes": list(dataset.classes),
        "dataset_id": dataset.dataset_id,
        "train_ids": dataset.sample_ids[prepared.train_indices].tolist(),
        "test_ids": dataset.sample_ids[prepared.test_indices].tolist(),
        "min_snr_db": min_snr_db,
        "training": asdict(cfg.training),
        "scaler": {
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "var": scaler.var_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_),
        },
    }
    path = cfg.paths.trained_ann / f"model-{model_id}.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    print(f"Model saved: {path}")


def load_artifact(model_id: str, cfg: Config) -> ModelArtifact:
    path = cfg.paths.trained_ann / f"model-{model_id}.pt"
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("Cannot load model safely; legacy checkpoints require retraining with saved preprocessing") from exc
    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported model version; legacy checkpoints require retraining")
    model = AMCClassifier(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    state = checkpoint["scaler"]
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(state["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(state["scale"], dtype=np.float64)
    scaler.var_ = np.asarray(state["var"], dtype=np.float64)
    scaler.n_features_in_ = len(scaler.mean_)
    scaler.n_samples_seen_ = state["n_samples_seen"]
    return ModelArtifact(
        model, scaler, tuple(checkpoint["feature_ids"]), tuple(checkpoint["classes"]),
        checkpoint["dataset_id"], checkpoint["train_ids"], checkpoint["test_ids"],
        checkpoint["min_snr_db"],
    )


def load_model(model_id: str, cfg: Config) -> AMCClassifier:
    return load_artifact(model_id, cfg).model


def train_model(
    model: AMCClassifier, prepared: PreparedData, cfg: Config,
    device: torch.device | None = None, min_snr_db: float | None = 10.0,
) -> tuple[AMCClassifier, str]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = cfg.training
    if settings.epochs < 1 or settings.batch_size < 2 or settings.learning_rate <= 0:
        raise ValueError("Training requires epochs >= 1, batch size >= 2 and learning rate > 0")
    model = model.to(device)
    x_train = _to_tensor(prepared.x_train).to(device)
    x_test = _to_tensor(prepared.x_test).to(device)
    y_train = torch.as_tensor(prepared.y_train, dtype=torch.long, device=device)
    y_test = torch.as_tensor(prepared.y_test, dtype=torch.long, device=device)
    optimizers = {"rmsprop": torch.optim.RMSprop, "adam": torch.optim.Adam, "nadam": torch.optim.NAdam}
    optimizer = optimizers[settings.optimizer](model.parameters(), lr=settings.learning_rate)
    # WGN has no SNR replicas. Weight present classes equally without duplicating frames.
    counts = torch.bincount(y_train, minlength=len(prepared.dataset.classes))
    weights = torch.zeros(len(counts), dtype=torch.float32, device=device)
    present = counts > 0
    weights[present] = len(y_train) / (int(present.sum()) * counts[present].float())
    criterion = nn.CrossEntropyLoss(weight=weights)
    history = {key: [] for key in ("loss", "accuracy", "val_loss", "val_accuracy")}
    for epoch in range(settings.epochs):
        model.train()
        permutation = torch.randperm(len(x_train), device=device)
        batch_count = min(math.ceil(len(x_train) / settings.batch_size), len(x_train) // 2)
        total_loss, correct, total_weight = 0.0, 0, 0.0
        # Balanced chunk lengths avoid singleton batches, which BatchNorm cannot train on.
        for indices in torch.tensor_split(permutation, batch_count):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_train[indices])
            loss = criterion(logits, y_train[indices])
            loss.backward()
            optimizer.step()
            weight = float(weights[y_train[indices]].sum().item())
            total_loss += loss.item() * weight
            total_weight += weight
            correct += int((logits.argmax(1) == y_train[indices]).sum().item())
        model.eval()
        with torch.no_grad():
            logits = model(x_test)
            validation_loss = criterion(logits, y_test).item()
            validation_accuracy = float((logits.argmax(1) == y_test).float().mean().item())
        history["loss"].append(total_loss / total_weight)
        history["accuracy"].append(correct / len(x_train))
        history["val_loss"].append(validation_loss)
        history["val_accuracy"].append(validation_accuracy)
        print(f"Epoch {epoch + 1}/{settings.epochs}: loss={history['loss'][-1]:.4f}, validation accuracy={validation_accuracy:.4f}")
    model_id = uuid.uuid4().hex[:12]
    save_model(model, model_id, prepared, cfg, min_snr_db)
    _plot_history(history, model_id, cfg)
    return model, model_id


def evaluate_by_snr(
    model: nn.Module, model_id: str, prepared: PreparedData, cfg: Config,
    device: torch.device | None = None,
    selection: str = "test",
) -> list[dict]:
    """Report only held-out frames, with WGN separate from numeric SNR curves."""
    device = device or next(model.parameters()).device
    model.to(device).eval()
    dataset = prepared.dataset
    indices = prepared.test_indices
    with torch.no_grad():
        predictions = model(_to_tensor(prepared.x_test).to(device)).argmax(1).cpu().numpy()
    labels, snrs = dataset.labels[indices], dataset.snr_db[indices]
    rows = []
    fig, axis = plt.subplots(figsize=(7, 4))
    for label in np.unique(labels):
        class_mask = labels == label
        class_snrs = np.unique(snrs[class_mask & np.isfinite(snrs)])
        accuracies = []
        for snr in class_snrs:
            mask = class_mask & (snrs == snr)
            accuracy = float(np.mean(predictions[mask] == labels[mask]))
            accuracies.append(accuracy * 100)
            rows.append({"modulation": dataset.classes[label], "snr_db": float(snr), "count": int(mask.sum()), "accuracy": accuracy})
        if len(class_snrs):
            axis.plot(class_snrs, accuracies, marker="o", label=dataset.classes[label])
        mask = class_mask & np.isnan(snrs)
        if mask.any():
            accuracy = float(np.mean(predictions[mask] == labels[mask]))
            rows.append({"modulation": dataset.classes[label], "snr_db": None, "count": int(mask.sum()), "accuracy": accuracy})
            print(f"{dataset.classes[label]} held-out accuracy (no SNR): {accuracy:.4f}")
    axis.set(xlabel="SNR [dB]", ylabel="Accuracy (%)", ylim=(0, 100))
    if axis.lines:
        axis.legend()
    cfg.paths.ensure_dirs()
    report_id = model_id if selection == "test" else f"{model_id}-{selection}"
    fig.savefig(cfg.paths.figures / f"accuracy-{report_id}.png", bbox_inches="tight")
    plt.close(fig)
    report = {
        "model_id": model_id, "dataset_id": dataset.dataset_id, "split": "held_out",
        "selection": selection, "sample_ids": dataset.sample_ids[indices].tolist(), "metrics": rows,
    }
    (cfg.paths.figures / f"evaluation-{report_id}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return rows


def confusion_matrix(
    model: nn.Module, model_id: str, x_test: np.ndarray, y_test: np.ndarray,
    cfg: Config, classes: tuple[str, ...] | None = None,
) -> None:
    classes = classes or cfg.signals.modulations_with_noise
    model.eval()
    with torch.no_grad():
        predictions = model(_to_tensor(x_test).to(next(model.parameters()).device)).argmax(1).cpu().numpy()
    matrix = np.zeros((len(classes), len(classes)), dtype=float)
    np.add.at(matrix, (y_test, predictions), 1)
    totals = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals != 0)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    axis.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes,
             yticklabels=classes, xlabel="Predicted label", ylabel="True label", title="Held-out confusion matrix")
    for row in range(len(classes)):
        for column in range(len(classes)):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center")
    fig.savefig(cfg.paths.figures / f"cm-{model_id}.png", bbox_inches="tight")
    plt.close(fig)


def _plot_history(history: dict[str, list[float]], model_id: str, cfg: Config) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        epochs = range(1, len(history[metric]) + 1)
        axis.plot(epochs, history[metric], label="Train")
        axis.plot(epochs, history[f"val_{metric}"], label="Held-out")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    fig.savefig(cfg.paths.figures / f"history-{model_id}.png", bbox_inches="tight")
    plt.close(fig)
