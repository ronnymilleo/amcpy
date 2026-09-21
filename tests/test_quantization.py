"""Deployment export preserves inference operations and signed ranges."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from amcpy.config import Config, Paths
from amcpy.nn_model import AMCClassifier
from amcpy.nn_quantization import (
    _find_best_q_format,
    _fold_inference_layers,
    _quantize_tensor,
    quantize,
)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_folded_classifier_matches_eval_without_mutation(activation):
    torch.manual_seed(5)
    model = AMCClassifier(3, 2, hl1=4, hl2=5, hl3=6, activation=activation)
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.running_mean.copy_(torch.randn_like(layer.running_mean))
            layer.running_var.copy_(torch.rand_like(layer.running_var) + 0.1)
    model.eval()
    x = torch.randn(12, 3)
    expected = model(x)
    model.train()
    folded = _fold_inference_layers(model)
    torch.testing.assert_close(folded(x), expected)
    assert model.training
    assert any(isinstance(layer, nn.BatchNorm1d) for layer in model.modules())
    assert not any(isinstance(layer, (nn.BatchNorm1d, nn.Dropout)) for layer in folded)


def test_calibration_runs_activation_and_preserves_negative_ranges(tmp_path):
    model = nn.Sequential(nn.Linear(1, 1), nn.Tanh(), nn.Linear(1, 1))
    with torch.no_grad():
        model[0].weight.fill_(8)
        model[0].bias.zero_()
        model[2].weight.fill_(1)
        model[2].bias.zero_()
    cfg = Config(paths=Paths(root=tmp_path))
    values, info = quantize(model, np.array([[-1.0], [1.0]]), cfg)
    assert values["weights"].dtype == np.int16
    assert info["Layer 1 outputs"] == "Q4.11"
    assert info["Layer 2 outputs"] == "Q1.14"
    metadata = json.loads((tmp_path / "arm-data/w_and_b.json").read_text())
    assert [op["operation"] for op in metadata["operations"]] == ["Linear", "Tanh", "Linear"]
    assert metadata["operations"][-1]["calibrated_min"] < -0.99
    assert metadata["operations"][-1]["weight_offset"] == 1
    assert (tmp_path / "arm-data/w_and_b.mat").is_file()


def test_signed_int16_limits_and_requires_grad():
    values = torch.tensor([-1.0, 32767 / 32768], requires_grad=True)
    assert _find_best_q_format(-1.0, 32767 / 32768) == "Q0.15"
    np.testing.assert_array_equal(_quantize_tensor(values, "Q0.15"), [-32768, 32767])
    assert _find_best_q_format(-32768, 32767) == "Q15.0"
    with pytest.raises(ValueError, match="exceeds"):
        _find_best_q_format(-32769, 1)
    with pytest.raises(ValueError, match="saturation"):
        _quantize_tensor(torch.tensor([1.0]), "Q0.15")
    with pytest.raises(ValueError, match="finite"):
        _find_best_q_format(0, float("nan"))


def test_negative_output_controls_format_and_overflow_leaves_no_export(tmp_path):
    model = nn.Sequential(nn.Linear(1, 1))
    with torch.no_grad():
        model[0].weight.fill_(10)
        model[0].bias.zero_()
    cfg = Config(paths=Paths(root=tmp_path))
    _, info = quantize(model, np.array([[-1.0], [0.0]]), cfg)
    assert info["Layer 1 outputs"] == "Q4.11"
    failing_cfg = Config(paths=Paths(root=tmp_path / "overflow"))
    with pytest.raises(ValueError, match="exceeds"):
        quantize(model, np.array([[4000.0]]), failing_cfg)
    assert not failing_cfg.paths.arm_data.exists()
