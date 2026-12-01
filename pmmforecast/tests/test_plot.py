"""Headless tests for pmmforecast.utils.plot.PlotManager.

Each public method is exercised against ``tmp_path`` ; we verify a PNG
is dropped on disk with non-zero size. Saves us from regressing the
plotting-side bugs that aren't caught by the math/CLI tests.
"""

from __future__ import annotations

import matplotlib as mpl

# Force the headless backend before matplotlib is imported by anything
# that this test pulls in.
mpl.use("Agg")

from pathlib import Path

import numpy as np
import pytest

from pmmforecast.utils.plot import PlotManager


@pytest.fixture
def plotter(tmp_path: Path) -> PlotManager:
    return PlotManager(
        plot=True,
        plot_dir=str(tmp_path),
        param_str="(test tuple)",
        start_predict_index=5,
        with_2sigma=True,
        n_exp=10,
    )


@pytest.fixture
def plotter_disabled(tmp_path: Path) -> PlotManager:
    """Same parameters but ``plot=False`` — every method should be a no-op."""
    return PlotManager(
        plot=False,
        plot_dir=str(tmp_path),
        param_str="off",
        start_predict_index=5,
        with_2sigma=True,
        n_exp=10,
    )


def _assert_png_written(directory: Path, n_expected: int = 1) -> None:
    pngs = list(directory.glob("*.png"))
    assert len(pngs) == n_expected, f"expected {n_expected} PNG, got {pngs}"
    for path in pngs:
        assert path.stat().st_size > 1000, f"PNG too small: {path} ({path.stat().st_size} bytes)"


class TestPlotInstantThMse:
    def test_writes_png(self, plotter: PlotManager, tmp_path: Path) -> None:
        th = np.linspace(1.0, 0.1, 10)
        plotter.plot_instant_th_mse(
            "ThInstantMSE_PMM",
            mean_key="mean_x",
            std_key="std_x",
            th_mse=th,
            files=[],
            color=0,
        )
        _assert_png_written(tmp_path)

    def test_disabled_is_noop(self, plotter_disabled: PlotManager, tmp_path: Path) -> None:
        plotter_disabled.plot_instant_th_mse(
            "ThInstantMSE_PMM",
            mean_key="mean_x",
            std_key="std_x",
            th_mse=np.linspace(1.0, 0.1, 10),
            files=[],
            color=0,
        )
        assert list(tmp_path.glob("*.png")) == []


class TestPlotInstantDiffThMse:
    def test_writes_png(self, plotter: PlotManager, tmp_path: Path) -> None:
        diff_th = np.linspace(0.1, 0.0, 10)
        plotter.plot_instant_diff_th_mse(
            "ThInstantDiffMSE",
            mean_key="diff_x",
            diff_th=diff_th,
            files=[],
        )
        _assert_png_written(tmp_path)


class TestPlotInstantDiffNumMse:
    def test_writes_png(self, plotter: PlotManager, tmp_path: Path) -> None:
        plotter.plot_instant_diff_num_mse(
            "NumInstantDiffMSE",
            diff_num_mse=np.linspace(0.05, 0.0, 10),
        )
        _assert_png_written(tmp_path)


class TestPlotInstantNumMse:
    def test_writes_png(self, plotter: PlotManager, tmp_path: Path) -> None:
        n = 10
        plotter.plot_instant_num_mse(
            "NumInstantMeanMSE_FilterPredict_X",
            pmm_mean=np.linspace(1.0, 0.1, n),
            pmm_std=np.full(n, 0.05),
            hmm_mean=np.linspace(1.0, 0.2, n),
            hmm_std=np.full(n, 0.07),
        )
        _assert_png_written(tmp_path)

    def test_with_2sigma_off(self, tmp_path: Path) -> None:
        """``with_2sigma=False`` skips the fill_between bands but still
        produces a valid PNG."""
        plotter = PlotManager(
            plot=True,
            plot_dir=str(tmp_path),
            param_str="x",
            start_predict_index=5,
            with_2sigma=False,
            n_exp=10,
        )
        n = 8
        plotter.plot_instant_num_mse(
            "NumInstantMeanMSE_FilterPredict_X",
            pmm_mean=np.linspace(1.0, 0.1, n),
            pmm_std=np.full(n, 0.05),
            hmm_mean=np.linspace(1.0, 0.2, n),
            hmm_std=np.full(n, 0.07),
        )
        _assert_png_written(tmp_path)


class TestPlotX:
    def test_writes_png(self, plotter: PlotManager, tmp_path: Path) -> None:
        n = 12
        # tab_filter_predict layout: [x, y, E[X|Y], Var[X|Y], cov_xy, var_yy].
        tab = np.zeros(shape=(n, 6))
        tab[:, 0] = np.sin(np.linspace(0, np.pi, n))  # x
        tab[:, 1] = np.cos(np.linspace(0, np.pi, n))  # y
        tab[:, 2] = tab[:, 0] * 0.9  # E[X|Y]
        tab[:, 3] = np.linspace(0.5, 0.1, n)  # Var
        tab[:, 4] = np.zeros(n)
        tab[:, 5] = np.zeros(n)
        plotter.plot_x(
            filename="trajectory.png",
            title="Test trajectory",
            tab_filter_predict=tab,
            mse_filter=0.05,
            mse_predict=0.12,
        )
        _assert_png_written(tmp_path)

    def test_with_2sigma_off(self, tmp_path: Path) -> None:
        plotter = PlotManager(
            plot=True,
            plot_dir=str(tmp_path),
            param_str="x",
            start_predict_index=5,
            with_2sigma=False,
            n_exp=10,
        )
        n = 12
        tab = np.zeros(shape=(n, 6))
        tab[:, 0] = np.linspace(0, 1, n)
        tab[:, 2] = tab[:, 0]
        tab[:, 3] = np.full(n, 0.05)
        plotter.plot_x("traj.png", "no sigma", tab, mse_filter=0.01, mse_predict=0.02)
        _assert_png_written(tmp_path)


class TestDrawNumericalRoundTrip:
    """``_draw_numerical`` reads numpy bundles dropped on disk by the
    predictor CLI. We round-trip a synthetic bundle to exercise the path."""

    def test_round_trip(self, plotter: PlotManager, tmp_path: Path) -> None:
        n = 8
        # Drop a numpy bundle the way ``run_predictor`` would. ``np.savez``
        # appends ``.npz`` if the filename does not already carry it; we
        # mirror what ``run_predictor.py`` writes — a literal ``.npy``
        # filename produced via ``open(... "wb") + np.savez`` — by opening
        # the file ourselves to bypass the auto-extension.
        bundle = tmp_path / "NumInstantDiffMSE_FilterPredict_8_5_3.npy"
        with bundle.open("wb") as f:
            np.savez(
                f,
                mean_x=np.linspace(1.0, 0.2, n),
                std_x=np.full(n, 0.05),
            )
        plotter.plot_instant_th_mse(
            "ThInstantMSE_PMM",
            mean_key="mean_x",
            std_key="std_x",
            th_mse=np.linspace(1.0, 0.1, n),
            files=[str(bundle)],
            color=1,
        )
        # The plot we wrote shouldn't include the bundle (different name).
        pngs = list(tmp_path.glob("*.png"))
        assert len(pngs) == 1
