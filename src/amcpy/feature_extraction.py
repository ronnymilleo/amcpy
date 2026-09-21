"""Stream raw frames into a flat, reproducible feature cache."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy.io

from amcpy.config import Config
from amcpy.dataset import FEATURE_VERSION, file_digest, metadata_fingerprint, read_cf32, read_manifest
from amcpy.features import calculate_features


def _extract(signal: np.ndarray) -> np.ndarray:
    values = np.asarray(calculate_features(list(range(1, 19)), signal), dtype=np.float32)
    if values.shape != (18,) or not np.isfinite(values).all():
        raise ValueError("Feature extraction produced nonfinite or invalid values")
    return values


def _legacy_frames(cfg: Config):
    path = cfg.paths.mat_data / cfg.paths.mat_filename
    for label, modulation in enumerate(cfg.signals.modulations_with_noise):
        key = cfg.signals.mat_info[modulation]
        matrix = scipy.io.loadmat(path, variable_names=[key])[key]
        if matrix.ndim != 3 or matrix.shape[0] != len(cfg.signals.snr_values) or matrix.shape[1] < cfg.signals.num_frames or matrix.shape[2] < cfg.signals.frame_size:
            raise ValueError(f"Invalid raw MAT dimensions for {modulation}: {matrix.shape}")
        for snr_index in range(matrix.shape[0]):
            for frame in range(cfg.signals.num_frames):
                signal = matrix[snr_index, frame, :cfg.signals.frame_size]
                if not np.isfinite(signal).all():
                    raise ValueError(f"Nonfinite raw samples for {modulation}")
                yield signal, label, None if modulation == "WGN" else float(cfg.signals.snr_values[snr_index]), f"{modulation}:legacy:{frame}", f"{modulation}:legacy:{frame}:{snr_index}"
        del matrix


def run_extraction(cfg: Config, manifest: Path | None = None, workers: int = 1) -> None:
    """Extract sequentially or in bounded batches using a single process pool."""
    if workers < 1:
        raise ValueError("workers must be at least one")
    classes = cfg.signals.modulations_with_noise
    if manifest is not None:
        manifest = Path(manifest)
        records = read_manifest(manifest, classes)
        frames = ((read_cf32(record), classes.index(record["modulation"]), record["snr_db"], record["group"], record["sample_id"]) for record in records)
        source = {"kind": "siggen", "manifest": str(manifest.resolve()), "manifest_sha256": file_digest(manifest)}
    else:
        frames = _legacy_frames(cfg)
        source = {"kind": "mat", "path": str((cfg.paths.mat_data / cfg.paths.mat_filename).resolve())}
    digest = hashlib.sha256(json.dumps({"source": source.get("manifest_sha256", source["kind"]), "classes": classes, "feature_version": FEATURE_VERSION}, sort_keys=True).encode())
    values, labels, snrs, groups, sample_ids = [], [], [], [], []
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while batch := list(islice(frames, max(1, workers * 4))):
            extracted = map(_extract, (row[0] for row in batch)) if pool is None else pool.map(_extract, (row[0] for row in batch))
            for row, features in zip(batch, extracted):
                signal, label, snr, group, sample_id = row
                digest.update(np.asarray(signal, dtype="<c8").tobytes())
                digest.update(json.dumps([label, snr, group, sample_id]).encode())
                values.append(features)
                labels.append(label)
                snrs.append(snr)
                groups.append(group)
                sample_ids.append(sample_id)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if not values:
        raise ValueError("Dataset contains no frames")
    directory = cfg.paths.calculated_features
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".extract-", dir=directory) as staging:
        staging = Path(staging)
        feature_path = staging / "features.npy"
        np.save(feature_path, np.asarray(values, dtype=np.float32), allow_pickle=False)
        metadata = {"version": 1, "feature_version": FEATURE_VERSION, "feature_ids": list(range(1, 19)), "classes": classes, "input_sha256": digest.hexdigest(), "source": source, "features_sha256": file_digest(feature_path), "labels": labels, "snr_db": snrs, "groups": groups, "sample_ids": sample_ids}
        metadata["dataset_id"] = metadata_fingerprint(metadata)
        metadata_path = staging / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Metadata is the completion marker; the checksum rejects an interrupted replacement.
        feature_path.replace(directory / "features.npy")
        metadata_path.replace(directory / "metadata.json")
    print(f"Extracted {len(values)} frames into {directory / 'features.npy'}")
