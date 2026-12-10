"""Plots must use dataset coordinates, including missing class/SNR combinations."""

from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import numpy as np

from amcpy import graphics
from amcpy.config import Config, FeatureConfig, Paths
from amcpy.dataset import FeatureDataset


def sample_dataset():
    return FeatureDataset(
        values=np.array([[10., 1.], [20., 3.], [30., 5.], [40., 7.], [50., 9.]]),
        labels=np.array([0, 0, 0, 1, 2]),
        snr_db=np.array([-3., -3., 17., 17., np.nan]),
        groups=np.array(["a", "b", "c", "d", "e"]),
        sample_ids=np.array(["a", "b", "c", "d", "e"]),
        dataset_id="test", feature_ids=(18, 1), classes=("BPSK", "QPSK", "WGN", "64QAM"),
    )


def test_feature_columns_and_actual_snr():
    data = sample_dataset()
    cfg = replace(Config(), features=FeatureConfig(used=(1, 18)))
    assert graphics._feature_columns(data, cfg) == [1, 0]
    series = list(graphics._series(data, 1))
    assert [entry[0] for entry in series] == ["BPSK", "QPSK"]
    np.testing.assert_array_equal(series[0][1], [-3, 17])
    np.testing.assert_array_equal(series[0][2], [2, 5])
    np.testing.assert_array_equal(series[0][3], [1, 0])
    np.testing.assert_array_equal(series[1][1], [17])
    assert graphics._without_snr(data, 1) == (["WGN"], [9.], [0.])


def test_generate_png_and_html(tmp_path, monkeypatch):
    cfg = replace(Config(), paths=Paths(root=tmp_path), features=FeatureConfig(used=(1,)))
    monkeypatch.setattr(graphics, "load_features", lambda _: sample_dataset())
    graphics.run_plots(cfg)
    expected = {"ft1_mean.png", "ft1_err.png", "ft1_no_snr.png", "all_plots.html", "no_snr_plots.html"}
    assert {path.name for path in cfg.paths.feature_figures.iterdir()} == expected
    assert all(path.stat().st_size > 0 for path in cfg.paths.feature_figures.iterdir())
