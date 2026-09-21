"""Validated siggen frames and portable feature datasets."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io

from amcpy.config import Config, SignalConfig

FEATURE_VERSION = 1


@dataclass(frozen=True)
class FeatureDataset:
    values: np.ndarray
    labels: np.ndarray
    snr_db: np.ndarray
    groups: np.ndarray
    sample_ids: np.ndarray
    dataset_id: str
    feature_ids: tuple[int, ...] = tuple(range(1, 19))
    classes: tuple[str, ...] = SignalConfig().modulations_with_noise


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_fingerprint(metadata: dict) -> str:
    """Bind cache identity to feature bytes and the complete interpretation contract."""
    contract = {key: value for key, value in metadata.items() if key != "dataset_id"}
    if "source" in contract:
        contract["source"] = {
            key: value for key, value in contract["source"].items()
            if key not in {"manifest", "path"}
        }
    payload = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _validate_contract(metadata: dict) -> None:
    ids, classes = metadata["feature_ids"], metadata["classes"]
    if not ids or any(type(item) is not int or item not in range(1, 19) for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Feature IDs must be unique integers from 1 through 18")
    if not classes or any(not isinstance(item, str) or not item for item in classes) or len(set(classes)) != len(classes):
        raise ValueError("Class names must be nonempty and unique")
    labels, snrs = metadata["labels"], metadata["snr_db"]
    groups, samples = metadata["groups"], metadata["sample_ids"]
    if not labels or any(len(items) != len(labels) for items in (snrs, groups, samples)):
        raise ValueError("Inconsistent feature metadata dimensions")
    group_labels = {}
    for label, snr, group, sample in zip(labels, snrs, groups, samples):
        if type(label) is not int or not 0 <= label < len(classes):
            raise ValueError("Invalid class label")
        if classes[label] == "WGN":
            if snr is not None:
                raise ValueError("WGN feature rows must have a null SNR")
        elif type(snr) not in (int, float) or not np.isfinite(snr):
            raise ValueError("Linear feature rows require finite SNR")
        if not isinstance(group, str) or not group or not isinstance(sample, str) or not sample:
            raise ValueError("Sample and group IDs must be nonempty strings")
        if group in group_labels and group_labels[group] != label:
            raise ValueError("A group cannot contain multiple classes")
        group_labels[group] = label
    if len(set(samples)) != len(samples):
        raise ValueError("Duplicate feature sample identities")


def read_manifest(path: Path, classes: tuple[str, ...]) -> list[dict]:
    """Validate a completed version-one siggen batch before extracting frames."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if len(records) < 3 or any(not isinstance(record, dict) for record in records):
        raise ValueError("Manifest must contain a header, frames, and completion summary")
    header, summary = records[0], records[-1]
    frames = records[1:-1]
    if header.get("kind") != "batch_header" or header.get("manifest_version") != 1:
        raise ValueError("Unsupported manifest version or header")
    if header.get("format") != "cf32_le":
        raise ValueError("Only cf32_le manifests are supported")
    if summary.get("kind") != "summary" or summary.get("completed") is not True:
        raise ValueError("Manifest batch is incomplete")
    if any(record.get("frame_count") != len(frames) for record in (header, summary)):
        raise ValueError("Manifest frame count does not match completion records")
    root = path.parent.resolve()
    seen_paths, seen_samples = set(), set()
    for record in frames:
        if record.get("kind") != "frame" or record.get("format") != "cf32_le":
            raise ValueError("Invalid frame record or format")
        size = record.get("frame_size")
        if type(size) is not int or size < 3 or size != header.get("frame_size"):
            raise ValueError("Invalid or inconsistent frame size")
        relative = Path(record.get("path", ""))
        resolved = (root / relative).resolve()
        if relative.is_absolute() or not resolved.is_relative_to(root) or resolved == root:
            raise ValueError("Frame path must stay inside the dataset directory")
        if resolved in seen_paths:
            raise ValueError("Duplicate frame path")
        seen_paths.add(resolved)
        if resolved.stat().st_size != size * 8:
            raise ValueError(f"Incorrect cf32 byte count: {relative}")
        modulation = str(record.get("waveform", "")).upper().replace("-", "")
        if modulation not in classes:
            raise ValueError(f"Unsupported modulation: {modulation}")
        for field in ("seed", "frame_index"):
            if type(record.get(field)) is not int or record[field] < 0:
                raise ValueError(f"Invalid {field}")
        snr = record.get("snr_db")
        if modulation == "WGN":
            if snr is not None:
                raise ValueError("WGN must have a null SNR")
        elif snr is None or not isinstance(snr, (int, float)) or not np.isfinite(snr):
            raise ValueError("Linear frames need a finite SNR label")
        group = f"{modulation}:{record['seed']}:{record['frame_index']}"
        sample_id = f"{group}:{snr}"
        if sample_id in seen_samples:
            raise ValueError("Duplicate frame identity")
        seen_samples.add(sample_id)
        record.update(resolved_path=resolved, modulation=modulation, group=group, sample_id=sample_id)
    return frames


def read_cf32(record: dict) -> np.ndarray:
    samples = np.fromfile(record["resolved_path"], dtype="<c8")
    if samples.size != record["frame_size"] or not np.isfinite(samples).all():
        raise ValueError(f"Invalid cf32 samples: {record['path']}")
    return samples


def load_features(cfg: Config) -> FeatureDataset:
    """Load a complete flat cache, falling back to legacy per-modulation MAT files."""
    directory = cfg.paths.calculated_features
    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("version") != 1 or metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Unsupported feature cache version; extract features again")
        _validate_contract(metadata)
        if metadata_fingerprint(metadata) != metadata.get("dataset_id"):
            raise ValueError("Feature metadata fingerprint mismatch; extract features again")
        feature_path = directory / "features.npy"
        if file_digest(feature_path) != metadata.get("features_sha256"):
            raise ValueError("Incomplete or inconsistent feature cache; extract features again")
        values = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        ids = tuple(metadata["feature_ids"])
        classes = tuple(metadata["classes"])
        labels = np.asarray(metadata["labels"], dtype=int)
        snr = np.asarray([np.nan if x is None else x for x in metadata["snr_db"]], dtype=float)
        groups = np.asarray(metadata["groups"], dtype=str)
        samples = np.asarray(metadata["sample_ids"], dtype=str)
        if values.ndim != 2 or values.shape[1] != len(ids) or any(len(x) != len(values) for x in (labels, snr, groups, samples)):
            raise ValueError("Inconsistent feature cache dimensions")
        if not np.isfinite(values).all() or np.any(labels < 0) or np.any(labels >= len(classes)):
            raise ValueError("Invalid feature values or class labels")
        if len(set(samples)) != len(samples):
            raise ValueError("Duplicate feature sample identities")
        return FeatureDataset(values, labels, snr, groups, samples, metadata["dataset_id"], ids, classes)
    if (directory / "features.npy").exists():
        raise ValueError("Feature cache is missing its completion metadata")
    values, labels, snrs, groups, samples = [], [], [], [], []
    contract = {"classes": cfg.signals.modulations_with_noise, "snr_values": cfg.signals.snr_values, "feature_ids": list(range(1, 19)), "mat_info": cfg.signals.mat_info, "feature_version": FEATURE_VERSION}
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode())
    for label, modulation in enumerate(cfg.signals.modulations_with_noise):
        path = directory / f"{modulation}_features.mat"
        if not path.exists() and modulation == "WGN":
            path = directory / "wgn_features.mat"
        key = cfg.signals.mat_info[modulation]
        matrix = scipy.io.loadmat(path, variable_names=[key])[key]
        if matrix.ndim != 3 or matrix.shape[0] != len(cfg.signals.snr_values) or matrix.shape[2] != 18:
            raise ValueError(f"Expected (snr, frames, 18) features: {path}")
        digest.update(file_digest(path).encode())
        values.extend(matrix.reshape(-1, 18))
        for snr_index in range(matrix.shape[0]):
            for frame in range(matrix.shape[1]):
                labels.append(label)
                snrs.append(np.nan if modulation == "WGN" else float(cfg.signals.snr_values[snr_index]))
                groups.append(f"{modulation}:legacy:{frame}")
                samples.append(f"{modulation}:legacy:{frame}:{snr_index}")
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Legacy feature cache contains nonfinite values")
    return FeatureDataset(array, np.asarray(labels), np.asarray(snrs), np.asarray(groups), np.asarray(samples), digest.hexdigest(), classes=cfg.signals.modulations_with_noise)
