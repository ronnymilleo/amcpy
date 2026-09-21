"""Regression checks for frame isolation, feature selection and saved inference."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch
from torch import nn

from amcpy.config import Config, FeatureConfig, Paths
from amcpy.dataset import FeatureDataset
from amcpy.main import _build_parser, _config_from_args
from amcpy.nn_model import AMCClassifier, evaluate_by_snr, load_artifact, save_model, train_model
from amcpy.preprocessing import prepare_data, select_features


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    rng = np.random.default_rng(121)
    rows, labels, snrs, groups, ids = [], [], [], [], []
    for label, modulation in enumerate(("BPSK", "WGN")):
        for frame in range(10):
            for snr in ((-10.0, 10.0, 20.0) if label == 0 else (np.nan,)):
                rows.append(rng.normal(size=18) + frame * 10)
                labels.append(label)
                snrs.append(snr)
                groups.append(f"{modulation}:{frame}")
                ids.append(f"{modulation}:{frame}:{snr}")
    dataset = FeatureDataset(
        np.asarray(rows, dtype=np.float32), np.asarray(labels), np.asarray(snrs),
        np.asarray(groups), np.asarray(ids), "fixture-v1", classes=("BPSK", "WGN"),
    )
    monkeypatch.setattr("amcpy.preprocessing.load_features", lambda cfg: dataset)
    cfg = Config(paths=Paths(root=tmp_path), features=FeatureConfig(used=(2, 4, 18)))
    cfg = replace(cfg, training=replace(cfg.training, epochs=1, batch_size=8, activation="tanh"))
    cfg.paths.ensure_dirs()
    return cfg, prepare_data(cfg)


def test_feature_ids_and_scaler_use_only_training_rows(prepared):
    cfg, data = prepared
    selected = select_features(data.dataset, cfg.features.used)
    np.testing.assert_array_equal(selected, data.dataset.values[:, [1, 3, 17]])
    np.testing.assert_allclose(data.scaler.mean_, selected[data.train_indices].mean(axis=0), rtol=1e-6)
    assert not np.allclose(data.scaler.mean_, selected.mean(axis=0))
    assert set(data.dataset.groups[data.train_indices]).isdisjoint(data.dataset.groups[data.test_indices])
    assert np.all(np.isnan(data.dataset.snr_db[data.train_indices]) | (data.dataset.snr_db[data.train_indices] >= 10))
    assert -10 in data.dataset.snr_db[data.test_indices]
    assert set(data.y_train) == {0, 1}
    assert data.x_train.shape == (24, 3)


def test_saved_model_restores_activation_scaler_split_and_feature_order(prepared):
    cfg, data = prepared
    torch.manual_seed(12)
    model = AMCClassifier(3, 2, activation="tanh", dropout=0.2).eval()
    with torch.no_grad():
        expected = model(torch.from_numpy(data.x_test))
    save_model(model, "roundtrip", data, cfg, 10)
    changed_cfg = replace(cfg, features=FeatureConfig(used=(1,)))
    artifact = load_artifact("roundtrip", changed_cfg)
    restored = artifact.prepare(data.dataset)
    assert artifact.feature_ids == (2, 4, 18)
    assert artifact.model.architecture["activation"] == "tanh"
    np.testing.assert_array_equal(restored.train_indices, data.train_indices)
    np.testing.assert_array_equal(restored.test_indices, data.test_indices)
    np.testing.assert_array_equal(restored.x_test, data.x_test)
    with torch.no_grad():
        torch.testing.assert_close(artifact.model(torch.from_numpy(restored.x_test)), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="dataset"):
        artifact.prepare(replace(data.dataset, dataset_id="different-dataset"))


def test_evaluation_only_counts_saved_holdout_and_separates_noise(prepared):
    cfg, data = prepared
    model = AMCClassifier(3, 2).eval()
    rows = evaluate_by_snr(model, "evaluation", data, cfg)
    assert sum(row["count"] for row in rows) == len(data.test_indices)
    assert {row["snr_db"] for row in rows if row["modulation"] == "BPSK"} == {-10, 10, 20}
    noise_rows = [row for row in rows if row["modulation"] == "WGN"]
    assert len(noise_rows) == 1 and noise_rows[0]["snr_db"] is None
    original = (cfg.paths.figures / "evaluation-evaluation.json").read_text()
    snrs = data.dataset.snr_db[data.test_indices]
    data.test_indices = data.test_indices[np.isnan(snrs) | (snrs >= 10)]
    evaluate_by_snr(model, "evaluation", data, cfg, selection="training")
    restricted = json.loads((cfg.paths.figures / "evaluation-evaluation-training.json").read_text())
    assert restricted["selection"] == "training"
    assert len(restricted["sample_ids"]) == len(data.test_indices)
    assert (cfg.paths.figures / "evaluation-evaluation.json").read_text() == original


def test_training_logits_singleton_tail_and_reload(prepared):
    cfg, data = prepared
    data.train_indices = data.train_indices[:17]
    model = AMCClassifier(3, 2, activation=cfg.training.activation)
    assert not any(isinstance(layer, nn.Softmax) for layer in model.modules())
    initial = model.layers[0].weight.detach().clone()
    trained, model_id = train_model(model, data, cfg, torch.device("cpu"))
    assert not torch.equal(initial, trained.layers[0].weight)
    loaded = load_artifact(model_id, cfg).model
    with torch.no_grad():
        torch.testing.assert_close(loaded(torch.from_numpy(data.x_test)), trained(torch.from_numpy(data.x_test)))


@pytest.mark.parametrize("command", ["train", "full"])
def test_cli_training_options_reach_effective_config(command, tmp_path):
    args = _build_parser().parse_args([
        command, "--root", str(tmp_path), "--epochs", "2", "--batch-size", "7",
        "--lr", "0.02", "--optimizer", "adam", "--dropout", "0.1",
        "--activation", "tanh", "--features", "1", "18",
    ])
    cfg = _config_from_args(args)
    assert (cfg.training.epochs, cfg.training.batch_size, cfg.training.learning_rate) == (2, 7, 0.02)
    assert (cfg.training.optimizer, cfg.training.dropout, cfg.training.activation) == ("adam", 0.1, "tanh")
    assert cfg.features.used == (1, 18)


def test_no_eligible_training_class_is_a_clear_error(prepared, monkeypatch):
    cfg, data = prepared
    with pytest.raises(ValueError, match="SNR selection excludes a class"):
        prepare_data(cfg, min_snr_db=100)
    with pytest.raises(ValueError, match="two independent frame groups"):
        monkeypatch.setattr("amcpy.preprocessing.load_features", lambda cfg: replace(data.dataset, groups=np.asarray(["same"] * len(data.dataset.values))))
        prepare_data(cfg)
