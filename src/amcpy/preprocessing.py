"""Select features and split originating frames before fitting preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from amcpy.config import Config
from amcpy.dataset import FeatureDataset, load_features


@dataclass
class PreparedData:
    dataset: FeatureDataset
    feature_ids: tuple[int, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    scaler: StandardScaler

    @property
    def x_train(self) -> np.ndarray:
        return self.transform(self.train_indices)

    @property
    def x_test(self) -> np.ndarray:
        return self.transform(self.test_indices)

    def transform(self, indices: np.ndarray) -> np.ndarray:
        values = select_features(self.dataset, self.feature_ids)[indices]
        return self.scaler.transform(values).astype(np.float32)

    @property
    def y_train(self) -> np.ndarray:
        return self.dataset.labels[self.train_indices]

    @property
    def y_test(self) -> np.ndarray:
        return self.dataset.labels[self.test_indices]


def select_features(dataset: FeatureDataset, feature_ids: tuple[int, ...]) -> np.ndarray:
    """Resolve public feature IDs to their stored columns without changing axes."""
    if not feature_ids or len(set(feature_ids)) != len(feature_ids):
        raise ValueError("Feature IDs must be nonempty and unique")
    try:
        columns = [dataset.feature_ids.index(feature_id) for feature_id in feature_ids]
    except ValueError as exc:
        raise ValueError("Requested feature is absent from the dataset") from exc
    values = dataset.values[:, columns]
    if not np.isfinite(values).all():
        raise ValueError("Selected features contain non-finite values")
    return values


def prepare_data(cfg: Config, min_snr_db: float | None = 10.0) -> PreparedData:
    """Hold out complete frame groups per class, then select training SNRs.

    WGN has no SNR and remains eligible for training. Test groups retain every
    SNR, allowing accuracy curves without reusing a training frame realization.
    """
    dataset = load_features(cfg)
    values = select_features(dataset, cfg.features.used)
    train_groups, test_groups = [], []
    for label in np.unique(dataset.labels):
        groups = np.unique(dataset.groups[dataset.labels == label])
        if len(groups) < 2:
            raise ValueError(f"Class {dataset.classes[label]} needs at least two independent frame groups")
        train, test = train_test_split(
            groups,
            test_size=cfg.training.test_size,
            random_state=cfg.training.random_state,
        )
        train_groups.extend(train)
        test_groups.extend(test)
    if set(train_groups) & set(test_groups):
        raise ValueError("Frame group IDs must identify a single class")

    train_mask = np.isin(dataset.groups, train_groups)
    if min_snr_db is not None:
        train_mask &= np.isnan(dataset.snr_db) | (dataset.snr_db >= min_snr_db)
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(np.isin(dataset.groups, test_groups))
    if set(dataset.labels[train_indices]) != set(dataset.labels):
        raise ValueError("Training SNR selection excludes a class; lower --min-snr-db")
    if len(train_indices) < 2:
        raise ValueError("Training requires at least two samples")
    scaler = StandardScaler().fit(values[train_indices])
    return PreparedData(dataset, cfg.features.used, train_indices, test_indices, scaler)


def preprocess_data(
    cfg: Config, mode: str = "training",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Compatibility wrapper for callers using the original tuple interface."""
    if mode not in {"training", "test"}:
        raise ValueError("Mode must be 'training' or 'test'")
    prepared = prepare_data(cfg, min_snr_db=10.0 if mode == "training" else None)
    return prepared.x_train, prepared.x_test, prepared.y_train, prepared.y_test, prepared.scaler
