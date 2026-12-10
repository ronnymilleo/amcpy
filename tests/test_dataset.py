"""Checks for binary dataset integrity and reproducible extraction."""
import json
from dataclasses import replace

import numpy as np
import pytest
import scipy.io

from amcpy.config import Config, Paths
from amcpy.dataset import load_features, read_cf32, read_manifest
from amcpy.feature_extraction import run_extraction


def make_manifest(tmp_path):
    rng = np.random.default_rng(42)
    records = [{"kind": "batch_header", "manifest_version": 1, "format": "cf32_le", "frame_count": 3, "frame_size": 64}]
    for index, (waveform, snr) in enumerate((("16-QAM", 0), ("16-QAM", 10), ("WGN", None))):
        signal = (rng.normal(size=64) + 1j * rng.normal(size=64)).astype("<c8")
        signal.tofile(tmp_path / f"frame{index}.cf32")
        records.append({"kind": "frame", "path": f"frame{index}.cf32", "waveform": waveform, "snr_db": snr, "seed": 42, "frame_index": 0, "format": "cf32_le", "frame_size": 64})
    records.append({"kind": "summary", "completed": True, "frame_count": 3})
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records))
    return path, records


def test_cf32_grouping_and_pool_match(tmp_path):
    manifest, _ = make_manifest(tmp_path)
    cfg = Config(paths=Paths(root=tmp_path))
    rows = read_manifest(manifest, cfg.signals.modulations_with_noise)
    assert rows[0]["group"] == rows[1]["group"]
    assert read_cf32(rows[0]).dtype == np.dtype("<c8")
    run_extraction(cfg, manifest)
    sequential = load_features(cfg)
    assert sequential.values.shape == (3, 18)
    assert sequential.labels.tolist() == [3, 3, 5]
    assert np.isnan(sequential.snr_db[-1])
    reference = sequential.values.copy()
    run_extraction(cfg, manifest, workers=2)
    parallel = load_features(cfg)
    np.testing.assert_array_equal(parallel.values, reference)
    assert sequential.dataset_id == parallel.dataset_id


@pytest.mark.parametrize("failure", ["incomplete", "count", "version", "format", "traversal", "size", "duplicate"])
def test_reject_invalid_manifest(tmp_path, failure):
    manifest, rows = make_manifest(tmp_path)
    if failure == "incomplete":
        rows.pop()
    elif failure == "count":
        rows[-1]["frame_count"] = 4
    elif failure == "version":
        rows[0]["manifest_version"] = 2
    elif failure == "format":
        rows[1]["format"] = "csv"
    elif failure == "traversal":
        rows[1]["path"] = "../outside.cf32"
    elif failure == "size":
        (tmp_path / rows[1]["path"]).write_bytes(b"bad")
    else:
        rows[2]["path"] = rows[1]["path"]
    manifest.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError):
        read_manifest(manifest, Config().signals.modulations_with_noise)


def test_failed_extraction_preserves_cache_and_detects_corruption(tmp_path):
    manifest, rows = make_manifest(tmp_path)
    cfg = Config(paths=Paths(root=tmp_path))
    run_extraction(cfg, manifest)
    old_id = load_features(cfg).dataset_id
    bad = np.full(64, complex(np.nan, 1), dtype="<c8")
    bad.tofile(tmp_path / rows[1]["path"])
    with pytest.raises(ValueError, match="samples"):
        run_extraction(cfg, manifest)
    assert load_features(cfg).dataset_id == old_id
    (cfg.paths.calculated_features / "features.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="inconsistent"):
        load_features(cfg)


def test_legacy_axes_lowercase_noise_and_groups(tmp_path):
    cfg = Config(paths=Paths(root=tmp_path))
    cfg = replace(cfg, signals=replace(cfg.signals, snr_values={0: "0", 1: "10"}))
    cfg.paths.calculated_features.mkdir()
    matrix = np.arange(2 * 3 * 18).reshape(2, 3, 18)
    for mod in cfg.signals.modulations_with_noise:
        name = "wgn" if mod == "WGN" else mod
        scipy.io.savemat(cfg.paths.calculated_features / f"{name}_features.mat", {cfg.signals.mat_info[mod]: matrix})
    dataset = load_features(cfg)
    assert dataset.values.shape == (36, 18)
    np.testing.assert_array_equal(dataset.values[:6], matrix.reshape(6, 18))
    assert dataset.groups[0] == dataset.groups[3]
    assert np.isnan(dataset.snr_db[-6:]).all()
    changed = replace(cfg, signals=replace(cfg.signals, snr_values={0: "2", 1: "12"}))
    assert load_features(changed).dataset_id != dataset.dataset_id


def test_legacy_raw_extraction_reads_each_variable_once(tmp_path, monkeypatch):
    cfg = Config(paths=Paths(root=tmp_path))
    cfg = replace(cfg, signals=replace(cfg.signals, snr_values={0: "0"}, num_frames=2, frame_size=64))
    cfg.paths.mat_data.mkdir()
    rng = np.random.default_rng(123)
    data = {key: rng.normal(size=(1, 2, 64)) + 1j * rng.normal(size=(1, 2, 64)) for key in cfg.signals.mat_info.values()}
    scipy.io.savemat(cfg.paths.mat_data / cfg.paths.mat_filename, data)
    original_loadmat = scipy.io.loadmat
    calls = []

    def loadmat(path, *, variable_names):
        calls.append(variable_names)
        return original_loadmat(path, variable_names=variable_names)

    monkeypatch.setattr(scipy.io, "loadmat", loadmat)
    run_extraction(cfg)
    assert calls == [[key] for key in cfg.signals.mat_info.values()]
    dataset = load_features(cfg)
    assert dataset.values.shape == (12, 18)
    assert len(set(dataset.sample_ids)) == 12


@pytest.mark.parametrize("field", ["labels", "groups", "sample_ids", "feature_ids", "classes", "snr_db"])
def test_cache_identity_binds_metadata(tmp_path, field):
    manifest, _ = make_manifest(tmp_path)
    cfg = Config(paths=Paths(root=tmp_path))
    run_extraction(cfg, manifest)
    path = cfg.paths.calculated_features / "metadata.json"
    metadata = json.loads(path.read_text())
    changes = {"labels": [0, 0, 5], "groups": ["changed:0", "changed:0", "WGN:42:0"], "sample_ids": ["a", "b", "c"], "feature_ids": list(range(18, 0, -1)), "classes": ["QPSK", "BPSK", "8PSK", "16QAM", "64QAM", "WGN"], "snr_db": [1, 10, None]}
    metadata[field] = changes[field]
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fingerprint"):
        load_features(cfg)


@pytest.mark.parametrize("field,value", [("feature_ids", [1] * 18), ("classes", ["BPSK"] * 6), ("snr_db", [None, 10, None]), ("snr_db", [0, 10, 0]), ("groups", ["same", "same", "same"])])
def test_cache_rejects_invalid_contract_even_with_updated_fingerprint(tmp_path, field, value):
    from amcpy.dataset import metadata_fingerprint
    manifest, _ = make_manifest(tmp_path)
    cfg = Config(paths=Paths(root=tmp_path))
    run_extraction(cfg, manifest)
    path = cfg.paths.calculated_features / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    metadata["dataset_id"] = metadata_fingerprint(metadata)
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_features(cfg)


def test_cache_identity_binds_feature_bytes(tmp_path):
    from amcpy.dataset import file_digest
    manifest, _ = make_manifest(tmp_path)
    cfg = Config(paths=Paths(root=tmp_path))
    run_extraction(cfg, manifest)
    features = cfg.paths.calculated_features / "features.npy"
    values = np.load(features)
    values[0, 0] += 1
    np.save(features, values)
    path = cfg.paths.calculated_features / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["features_sha256"] = file_digest(features)
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fingerprint"):
        load_features(cfg)


def test_actual_siggen_protocol(tmp_path):
    import os
    from pathlib import Path
    import shutil
    import subprocess

    executable = os.environ.get("SIGGEN_EXECUTABLE") or shutil.which("siggen")
    if executable is None:
        candidate = Path(__file__).resolve().parents[3] / "siggen/build/headless/bin/siggen"
        if candidate.is_file():
            executable = str(candidate)
    if executable is None:
        pytest.skip("Set SIGGEN_EXECUTABLE to run the siggen integration test")
    output = tmp_path / "generated"
    subprocess.run([executable, "batch", "--modulations", "16-QAM", "WGN", "--seeds", "42", "--snrs-db=0,10", "--frame-size", "64", "--frames-per-point", "1", "--output-dir", str(output), "--format", "cf32"], check=True, capture_output=True, text=True)
    manifest = output / "manifest.jsonl"
    cfg = Config(paths=Paths(root=tmp_path))
    records = read_manifest(manifest, cfg.signals.modulations_with_noise)
    assert len(records) == 3
    assert {row["format"] for row in records} == {"cf32_le"}
    run_extraction(cfg, manifest)
    assert load_features(cfg).values.shape == (3, 18)


def test_identical_relocated_dataset_preserves_identity(tmp_path):
    import shutil
    original = tmp_path / "original"
    original.mkdir()
    manifest, _ = make_manifest(original)
    cfg = Config(paths=Paths(root=original))
    run_extraction(cfg, manifest)
    identity = load_features(cfg).dataset_id
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    relocated_cfg = Config(paths=Paths(root=relocated))
    run_extraction(relocated_cfg, relocated / "manifest.jsonl")
    assert load_features(relocated_cfg).dataset_id == identity
