"""Export a calibrated, BatchNorm-folded inference graph as signed int16."""

from __future__ import annotations

import copy
import json

import numpy as np
import scipy.io
import torch
from torch import nn

from amcpy.config import Config

# M excludes the sign bit; M + N + 1 = 16.
_Q_RANGE = {
    f"Q{m}.{15 - m}": (-float(2**m), float(2**m - 2 ** (m - 15)))
    for m in range(16)
}


def _find_best_q_format(min_val: float, max_val: float) -> str:
    """Choose maximum fractional precision without saturation."""
    if not np.isfinite([min_val, max_val]).all() or min_val > max_val:
        raise ValueError("Quantization requires a finite, ordered range")
    for name, (lo, hi) in _Q_RANGE.items():
        if lo <= min_val and max_val <= hi:
            return name
    raise ValueError(f"Range [{min_val}, {max_val}] exceeds signed int16 Q formats")


def _quantize_tensor(tensor: torch.Tensor, q_format: str) -> np.ndarray:
    values = tensor.detach().cpu().to(torch.float64).numpy()
    lo, hi = _Q_RANGE[q_format]
    if not np.isfinite(values).all() or np.any(values < lo) or np.any(values > hi):
        raise ValueError(f"Tensor exceeds {q_format}; saturation is not allowed")
    scale = 2 ** int(q_format.split(".")[1])
    return np.rint(values * scale).astype(np.int16)


def _fold_inference_layers(model: nn.Module) -> nn.Sequential:
    """Copy the supported sequential classifier and fold adjacent Linear/BN."""
    copied = copy.deepcopy(model).cpu().eval()
    sequence = copied if isinstance(copied, nn.Sequential) else getattr(copied, "layers", None)
    if not isinstance(sequence, nn.Sequential):
        raise ValueError("Quantization requires a sequential classifier")
    layers: list[nn.Module] = []
    for layer in sequence:
        if isinstance(layer, nn.BatchNorm1d):
            if not layers or not isinstance(layers[-1], nn.Linear):
                raise ValueError("BatchNorm must immediately follow Linear")
            layers[-1] = torch.nn.utils.fusion.fuse_linear_bn_eval(layers[-1], layer)
        elif isinstance(layer, nn.Dropout):
            continue
        elif isinstance(layer, (nn.Linear, nn.ReLU, nn.Tanh, nn.Sigmoid, nn.Identity)):
            layers.append(layer)
        else:
            raise ValueError(f"Unsupported deployment operation: {type(layer).__name__}")
    if not layers or not any(isinstance(layer, nn.Linear) for layer in layers):
        raise ValueError("Quantization requires at least one Linear layer")
    return nn.Sequential(*layers).eval()


def quantize(
    model: nn.Module, sample_input: np.ndarray, cfg: Config
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Export weights, biases and graph metadata calibrated on scaled inputs.

    Calibration describes observed floating-point ranges, not a guarantee for
    unseen inputs or fixed-point firmware accuracy. The original model is intact.
    """
    graph = _fold_inference_layers(model)
    x = torch.as_tensor(np.asarray(sample_input), dtype=torch.float32)
    if x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Calibration input must be a nonempty finite 2D array")
    info: dict[str, str] = {}
    weights, biases, operations = [], [], []
    info["Input"] = _find_best_q_format(float(x.min()), float(x.max()))
    current_format = info["Input"]
    linear_index = 0
    weight_offset = bias_offset = 0
    with torch.no_grad():
        for layer in graph:
            operation = {"operation": type(layer).__name__, "input_q_format": current_format}
            if isinstance(layer, nn.Linear):
                linear_index += 1
                prefix = f"Layer {linear_index}"
                bias = layer.bias if layer.bias is not None else torch.zeros(layer.out_features)
                qw = _find_best_q_format(float(layer.weight.min()), float(layer.weight.max()))
                qb = _find_best_q_format(float(bias.min()), float(bias.max()))
                info[f"{prefix} weights"] = qw
                info[f"{prefix} biases"] = qb
                info[f"{prefix} inputs"] = current_format
                w = _quantize_tensor(layer.weight, qw).T.flatten()
                b = _quantize_tensor(bias, qb).flatten()
                weights.append(w)
                biases.append(b)
                operation.update(
                    weight_shape=list(layer.weight.shape), bias_shape=list(bias.shape),
                    weight_offset=weight_offset, bias_offset=bias_offset,
                    weight_q_format=qw, bias_q_format=qb,
                )
                weight_offset += w.size
                bias_offset += b.size
            x = layer(x)
            current_format = _find_best_q_format(float(x.min()), float(x.max()))
            operation.update(output_q_format=current_format,
                             calibrated_min=float(x.min()), calibrated_max=float(x.max()))
            operations.append(operation)
            if isinstance(layer, nn.Linear):
                info[f"Layer {linear_index} outputs"] = current_format
    metadata = {
        "schema_version": 1,
        "dtype": "int16",
        "q_convention": "M excludes sign bit; M + N + 1 = 16; value = integer / 2**N",
        "weight_storage": "Each (out_features, in_features) weight is transposed then flattened in C order",
        "batch_norm_folded": True,
        "dropout_removed": True,
        "output": "logits",
        "firmware_validated": False,
        "calibration_samples": int(sample_input.shape[0]),
        "operations": operations,
        "q_formats": info,
    }
    save_dict = {"weights": np.concatenate(weights), "biases": np.concatenate(biases)}
    cfg.paths.arm_data.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(str(cfg.paths.arm_data / "w_and_b.mat"), save_dict)
    (cfg.paths.arm_data / "w_and_b.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return save_dict, info
