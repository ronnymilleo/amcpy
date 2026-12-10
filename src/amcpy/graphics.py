"""Plot extracted features using the SNR and class metadata in the dataset."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from amcpy.config import Config
from amcpy.dataset import FeatureDataset, load_features


def _feature_columns(data: FeatureDataset, cfg: Config) -> list[int]:
    """Resolve public, one-based feature IDs against the saved column order."""
    if not cfg.features.used:
        raise ValueError("Select at least one feature to plot")
    try:
        return [data.feature_ids.index(fid) for fid in cfg.features.used]
    except ValueError as exc:
        raise ValueError("Requested plotting features are missing from the dataset") from exc


def _series(data: FeatureDataset, column: int):
    """Yield statistics only for class/SNR combinations actually present."""
    for label, name in enumerate(data.classes):
        class_mask = data.labels == label
        snrs = np.unique(data.snr_db[class_mask & np.isfinite(data.snr_db)])
        if snrs.size:
            samples = [data.values[class_mask & (data.snr_db == snr), column] for snr in snrs]
            yield name, snrs, np.array([np.mean(x) for x in samples]), np.array([np.std(x) for x in samples])


def _without_snr(data: FeatureDataset, column: int):
    """Keep noise and other SNR-independent samples on a categorical axis."""
    names, means, deviations = [], [], []
    for label, name in enumerate(data.classes):
        mask = (data.labels == label) & np.isnan(data.snr_db)
        if np.any(mask):
            values = data.values[mask, column]
            names.append(name)
            means.append(float(np.mean(values)))
            deviations.append(float(np.std(values)))
    return names, means, deviations


def _save_curves(data: FeatureDataset, cfg: Config, columns: list[int]) -> None:
    for fid, column in zip(cfg.features.used, columns):
        series = list(_series(data, column))
        for errorbars, suffix in [(False, "mean"), (True, "err")]:
            if not series:
                continue
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            for name, snrs, means, deviations in series:
                if errorbars:
                    ax.errorbar(snrs, means, yerr=deviations, marker="o", label=name)
                else:
                    ax.plot(snrs, means, marker="o", label=name)
            ax.set_xlabel("SNR [dB]")
            ax.set_ylabel(cfg.features.names[fid])
            ax.legend()
            fig.savefig(cfg.paths.feature_figures / f"ft{fid}_{suffix}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
        names, means, deviations = _without_snr(data, column)
        if names:
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            ax.bar(names, means, yerr=deviations, capsize=4)
            ax.set_xlabel("Class (SNR not applicable)")
            ax.set_ylabel(cfg.features.names[fid])
            fig.savefig(cfg.paths.feature_figures / f"ft{fid}_no_snr.png", dpi=300, bbox_inches="tight")
            plt.close(fig)


def _save_html(data: FeatureDataset, cfg: Config, columns: list[int]) -> None:
    cols = min(3, len(columns))
    fig = make_subplots(rows=(len(columns) + cols - 1) // cols, cols=cols, subplot_titles=cfg.features.used_names)
    noise = make_subplots(rows=(len(columns) + cols - 1) // cols, cols=cols, subplot_titles=cfg.features.used_names)
    has_noise = False
    seen_classes = set()
    colors = [to_hex(color) for color in plt.rcParams["axes.prop_cycle"].by_key()["color"]]
    for index, column in enumerate(columns):
        row, col = index // cols + 1, index % cols + 1
        for name, snrs, means, deviations in _series(data, column):
            fig.add_trace(go.Scatter(
                x=snrs, y=means, error_y=dict(type="data", array=deviations),
                mode="lines+markers", name=name, legendgroup=name,
                showlegend=name not in seen_classes,
                line=dict(color=colors[data.classes.index(name) % len(colors)]),
            ), row=row, col=col)
            seen_classes.add(name)
        fig.update_xaxes(title_text="SNR [dB]", row=row, col=col)
        names, means, deviations = _without_snr(data, column)
        if names:
            has_noise = True
            noise.add_trace(go.Bar(x=names, y=means, error_y=dict(type="data", array=deviations), showlegend=False), row=row, col=col)
            noise.update_xaxes(title_text="Class (SNR not applicable)", row=row, col=col)
    fig.update_layout(title="Feature means and standard deviations by SNR")
    fig.write_html(str(cfg.paths.feature_figures / "all_plots.html"))
    if has_noise:
        noise.update_layout(title="SNR-independent feature means and standard deviations")
        noise.write_html(str(cfg.paths.feature_figures / "no_snr_plots.html"))


def run_plots(cfg: Config) -> None:
    """Save PNG and interactive HTML plots for the available dataset samples."""
    data = load_features(cfg)
    columns = _feature_columns(data, cfg)
    cfg.paths.ensure_dirs()
    _save_curves(data, cfg, columns)
    _save_html(data, cfg, columns)
    print("All plots generated!")
