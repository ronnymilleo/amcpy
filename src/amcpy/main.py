"""Command-line entry point for extraction, training, and reproducible evaluation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from amcpy.config import Config, FeatureConfig, Paths, TrainingConfig
from amcpy.dataset import load_features
from amcpy.feature_extraction import run_extraction
from amcpy.graphics import run_plots
from amcpy.nn_model import AMCClassifier, confusion_matrix, evaluate_by_snr, load_artifact, train_model
from amcpy.nn_quantization import quantize
from amcpy.preprocessing import prepare_data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AMCPy — Automatic Modulation Classification")
    commands = parser.add_subparsers(dest="command", required=True)
    defaults = TrainingConfig()
    for name, description in (
        ("extract", "Extract features from siggen CF32 or legacy MAT data"),
        ("plot", "Plot cached features"),
        ("train", "Train a classifier from cached features"),
        ("eval", "Evaluate the saved held-out split"),
        ("quantize", "Export calibrated fixed-point parameters"),
        ("full", "Extract, plot, train, and evaluate"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--root", type=Path, default=Path.cwd(), help="Data and output root (default: current directory)")
        if name in {"extract", "full"}:
            command.add_argument("--manifest", type=Path, help="Completed siggen manifest.jsonl; omit to read mat-data/all_modulations.mat")
            command.add_argument("--workers", type=int, default=1, help="Extraction processes (default: sequential)")
        if name in {"train", "full", "plot"}:
            command.add_argument("--features", type=int, nargs="+", default=list(FeatureConfig().used), help="Feature IDs, numbered 1 through 18")
        if name in {"train", "full"}:
            command.add_argument("--epochs", type=int, default=defaults.epochs)
            command.add_argument("--batch-size", type=int, default=defaults.batch_size)
            command.add_argument("--lr", type=float, default=defaults.learning_rate)
            command.add_argument("--dropout", type=float, default=defaults.dropout)
            command.add_argument("--optimizer", choices=["rmsprop", "adam", "nadam"], default=defaults.optimizer)
            command.add_argument("--activation", choices=["relu", "tanh", "sigmoid"], default=defaults.activation)
            command.add_argument("--seed", type=int, default=defaults.random_state)
            command.add_argument("--test-size", type=float, default=defaults.test_size)
            selection = command.add_mutually_exclusive_group()
            selection.add_argument("--min-snr-db", type=float, default=10.0, help="Minimum training SNR in dB; WGN always included")
            selection.add_argument("--all-snrs", action="store_true", help="Train on all available SNRs")
        if name in {"train", "full", "eval"}:
            command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        if name in {"eval", "quantize"}:
            command.add_argument("model_id", nargs="?", help="Saved model ID (default: newest model)")
        if name == "eval":
            command.add_argument("--mode", choices=["training", "test"], default="test", help="test: all held-out SNRs; training: held-out SNRs matching the training selection")
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config(paths=Paths(root=args.root.resolve()))
    if hasattr(args, "features"):
        ids = tuple(args.features)
        if not ids or len(set(ids)) != len(ids) or any(feature_id not in range(1, 19) for feature_id in ids):
            raise ValueError("Feature IDs must be unique integers between 1 and 18")
        cfg = replace(cfg, features=FeatureConfig(used=ids))
    if args.command in {"train", "full"}:
        if args.epochs < 1 or args.batch_size < 2:
            raise ValueError("epochs must be >= 1 and batch-size must be >= 2")
        if not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.dropout < 1:
            raise ValueError("lr must be positive and finite; dropout must be in [0, 1)")
        if not 0 < args.test_size < 1 or not np.isfinite(args.min_snr_db):
            raise ValueError("test-size must be in (0, 1); min-snr-db must be finite")
        if not 0 <= args.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        cfg = replace(cfg, training=replace(
            cfg.training, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.lr, dropout=args.dropout, optimizer=args.optimizer,
            activation=args.activation, random_state=args.seed, test_size=args.test_size,
        ))
    return cfg


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu")
    return torch.device(name)


def _resolve_model_id(cfg: Config, model_id: str | None) -> str:
    if model_id:
        if Path(model_id).name != model_id:
            raise ValueError("Model ID must be a name, not a path")
        return model_id
    models = sorted(cfg.paths.trained_ann.glob("model-*.pt"), key=lambda path: path.stat().st_mtime_ns)
    if not models:
        raise FileNotFoundError(f"No models found in {cfg.paths.trained_ann}")
    return models[-1].stem.removeprefix("model-")


def cmd_extract(cfg: Config, args: argparse.Namespace) -> None:
    run_extraction(cfg, args.manifest, args.workers)


def cmd_plot(cfg: Config, args: argparse.Namespace) -> None:
    run_plots(cfg)


def cmd_train(cfg: Config, args: argparse.Namespace) -> None:
    np.random.seed(cfg.training.random_state)
    torch.manual_seed(cfg.training.random_state)
    minimum = None if args.all_snrs else args.min_snr_db
    prepared = prepare_data(cfg, min_snr_db=minimum)
    settings = cfg.training
    model = AMCClassifier(
        cfg.features.num_used, len(prepared.dataset.classes),
        hl1=settings.layer_size_hl1, hl2=settings.layer_size_hl2,
        hl3=settings.layer_size_hl3, dropout=settings.dropout, activation=settings.activation,
    )
    print(f"Train: {len(prepared.train_indices)} frames; held-out: {len(prepared.test_indices)} frames")
    model, model_id = train_model(model, prepared, cfg, _device(args.device), minimum)
    evaluate_by_snr(model, model_id, prepared, cfg)
    confusion_matrix(model, model_id, prepared.x_test, prepared.y_test, cfg, prepared.dataset.classes)


def cmd_eval(cfg: Config, args: argparse.Namespace) -> None:
    model_id = _resolve_model_id(cfg, args.model_id)
    artifact = load_artifact(model_id, cfg)
    prepared = artifact.prepare(load_features(cfg))
    if args.mode == "training" and artifact.min_snr_db is not None:
        snrs = prepared.dataset.snr_db[prepared.test_indices]
        prepared.test_indices = prepared.test_indices[np.isnan(snrs) | (snrs >= artifact.min_snr_db)]
        if not len(prepared.test_indices):
            raise ValueError("No held-out frames match the saved training SNR selection")
    evaluate_by_snr(artifact.model, model_id, prepared, cfg, _device(args.device), selection=args.mode)
    report_id = model_id if args.mode == "test" else f"{model_id}-{args.mode}"
    confusion_matrix(artifact.model, report_id, prepared.x_test, prepared.y_test, cfg, artifact.classes)


def cmd_quantize(cfg: Config, args: argparse.Namespace) -> None:
    model_id = _resolve_model_id(cfg, args.model_id)
    artifact = load_artifact(model_id, cfg)
    prepared = artifact.prepare(load_features(cfg))
    cfg.paths.ensure_dirs()
    _, formats = quantize(artifact.model, prepared.x_train, cfg)
    preprocessing = {
        "model_id": model_id, "dataset_id": artifact.dataset_id,
        "feature_ids": artifact.feature_ids, "classes": artifact.classes,
        "mean": artifact.scaler.mean_.tolist(), "scale": artifact.scaler.scale_.tolist(),
        "transform": "(features - mean) / scale, before fixed-point input conversion",
    }
    (cfg.paths.arm_data / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2) + "\n")
    for name, value in formats.items():
        print(f"{name}: {value}")


def cmd_full(cfg: Config, args: argparse.Namespace) -> None:
    cmd_extract(cfg, args)
    cmd_plot(cfg, args)
    cmd_train(cfg, args)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        cfg = _config_from_args(args)
        cfg.paths.ensure_dirs()
        commands = {"extract": cmd_extract, "plot": cmd_plot, "train": cmd_train,
                    "eval": cmd_eval, "quantize": cmd_quantize, "full": cmd_full}
        commands[args.command](cfg, args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
