"""Plotting helpers for the PMM/HMM filtering and prediction experiments."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator

from pmmforecast.utils.plot_settings import BIGGER_SIZE, COLOR_CYCLE, DPI, FACECOLOR, MEDIUM_SIZE


class PlotManager:
    """Centralised plotting utilities for filter / predict / theoretical MSE figures."""

    def __init__(
        self,
        plot: bool,
        plot_dir: str,
        param_str: str,
        start_predict_index: int = 10**100,
        with_2sigma: bool = True,
        n_exp: int = -1,
    ) -> None:
        self.plot = plot
        self.plot_dir = plot_dir
        self.param_str = param_str
        self.start_predict_index = start_predict_index
        self.n_exp = n_exp
        self.with_2sigma = with_2sigma

    # ------------------------------------------------------------------ helpers

    def _fill_two_regions(self, ax: Any, tab: np.ndarray) -> None:
        n_samples = tab.shape[0]
        trange = range(n_samples)

        zero1 = np.zeros(shape=(min(n_samples, self.start_predict_index + 1)))
        ax.fill_between(
            trange[0 : self.start_predict_index + 1],
            zero1,
            tab[0 : self.start_predict_index + 1],
            facecolor=COLOR_CYCLE[7],
            alpha=0.1,
        )
        text = np.round(np.sum(tab[0 : self.start_predict_index + 1]), 3)
        ax.annotate(
            text,
            xy=((min(self.start_predict_index, n_samples)) - 1, 0.0),
            xycoords="data",
            ha="right",
            color=COLOR_CYCLE[2],
            bbox={"boxstyle": "square", "fc": COLOR_CYCLE[2], "alpha": 0.1, "ec": "k", "lw": 1},
        )

        if self.start_predict_index + 1 <= n_samples:
            zero2 = np.zeros(shape=(n_samples - self.start_predict_index))
            ax.fill_between(
                trange[self.start_predict_index :],
                zero2,
                tab[self.start_predict_index :],
                facecolor=COLOR_CYCLE[8],
                alpha=0.1,
            )
            text = np.round(np.sum(tab[self.start_predict_index :]), 3)
            ax.annotate(
                text,
                xy=((min(self.start_predict_index, n_samples)) + 1, 0.0),
                xycoords="data",
                ha="left",
                color=COLOR_CYCLE[3],
                bbox={"boxstyle": "square", "fc": COLOR_CYCLE[3], "alpha": 0.1, "ec": "k", "lw": 1},
            )

    def _draw_numerical(
        self,
        ax: Any,
        files: Sequence[str],
        mean_key: str,
        std_key: str | None = None,
        color: int = 0,
    ) -> float:
        max_num = 0.0
        for filename in files:
            path = Path(filename)
            n_exp = int(path.stem.split("_")[-1])
            with path.open("rb") as f:
                npz = np.load(f)
                mean_numerical = npz[mean_key]
                std_numerical = npz[std_key] if std_key is not None else None
            max_num = max(max_num, max(mean_numerical))
            trange = range(mean_numerical.shape[0])
            ax.plot(
                trange,
                mean_numerical,
                label=f"Numerical — {n_exp} exp",
                color=COLOR_CYCLE[color],
                linewidth=1,
                linestyle="dashed",
            )
            if std_numerical is not None and self.with_2sigma:
                lower = mean_numerical[trange] - 2.0 * std_numerical[trange]
                upper = mean_numerical[trange] + 2.0 * std_numerical[trange]
                ax.fill_between(
                    trange,
                    lower,
                    upper,
                    alpha=0.1,
                    color=COLOR_CYCLE[color],
                    linewidth=0.5,
                    label=r"$\pm 2 \sigma$",
                )
        return max_num

    def _open_figure(self, n_samples: int) -> tuple[int, range, Any]:
        trange = range(0, n_samples)
        _fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=FACECOLOR)
        ax.set_xlim((float(trange[0]), float(trange[-1])))
        return n_samples, trange, ax

    def _close_figure(self, ax: Any, title: str, full_path: str) -> None:
        ax.legend()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.subplots_adjust(top=0.85)
        plt.title(title, y=1.15, fontsize=BIGGER_SIZE)
        plt.suptitle("Original model: " + self.param_str, fontsize=MEDIUM_SIZE)
        plt.savefig(full_path, bbox_inches="tight", dpi=DPI, facecolor=FACECOLOR)
        plt.close()

    def _plot_k0_line(self, ax: Any, trange: range, n_samples: int) -> None:
        ax.axvline(self.start_predict_index, 0.0, 1.0, color="m", linewidth=1, linestyle="dashed")
        if self.start_predict_index <= trange[-1]:
            ax.annotate(
                "k=0",
                xy=(self.start_predict_index / n_samples, -0.03),
                xycoords="axes fraction",
                ha="center",
                va="center",
                annotation_clip=False,
                color="m",
            )

    # ------------------------------------------------------------------ public

    def plot_instant_th_mse(
        self,
        tag: str,
        mean_key: str,
        std_key: str,
        th_mse: np.ndarray,
        files: Sequence[str],
        color: int,
    ) -> None:
        if not self.plot:
            return
        n_samples, trange, ax = self._open_figure(th_mse.shape[0])
        self._draw_numerical(ax, files, mean_key, std_key, color)
        ax.plot(
            trange,
            th_mse,
            label="Theoretical",
            linewidth=1,
            alpha=0.2,
            color=COLOR_CYCLE[color],
        )
        ax.axhline(1.0, 0, 1, color="k", linewidth=0.5, linestyle="dashed")
        self._plot_k0_line(ax, trange, n_samples)
        self._fill_two_regions(ax, th_mse)
        title = "Theoretical MSE for " + tag.split("_")[1] + "\nComparison with numerical estimation"
        full_path = str(Path(self.plot_dir) / f"{tag}_{n_samples}_{self.start_predict_index}.png")
        self._close_figure(ax, title, full_path)

    def plot_instant_diff_th_mse(
        self,
        tag: str,
        mean_key: str,
        diff_th: np.ndarray,
        files: Sequence[str] = (),
    ) -> None:
        if not self.plot:
            return
        n_samples, trange, ax = self._open_figure(diff_th.shape[0])
        self._draw_numerical(ax, files, mean_key)
        ax.plot(trange, diff_th, label="Theoretical", color="k", linewidth=1, alpha=0.2)
        self._plot_k0_line(ax, trange, n_samples)
        self._fill_two_regions(ax, diff_th)
        title = (
            r"Computation of $E\left[ \left|\left| E_{\text{PMM}}\left[X_{n+k}"
            r" \left| Y_1^n\right.\right] - E_{\text{HMM}}\left[X_{n+k} \left|"
            r" Y_1^n\right. \right]\right|\right|^2\right]$"
            "\nComparison with numerical estimation"
        )
        full_path = str(Path(self.plot_dir) / f"{tag}_{n_samples}_{self.start_predict_index}.png")
        self._close_figure(ax, title, full_path)

    def plot_instant_diff_num_mse(self, tag: str, diff_num_mse: np.ndarray) -> None:
        if not self.plot:
            return
        n_samples, trange, ax = self._open_figure(diff_num_mse.shape[0])
        ax.plot(
            trange,
            diff_num_mse,
            label="Diff MSE HMM-PMM",
            color="k",
            linewidth=1,
            linestyle="dashed",
        )
        self._plot_k0_line(ax, trange, n_samples)
        title = "Empirical MSE difference between PMM and HMM"
        full_path = str(Path(self.plot_dir) / f"{tag}_{n_samples}_{self.start_predict_index}_{self.n_exp}.png")
        self._close_figure(ax, title, full_path)

    def plot_instant_num_mse(
        self,
        tag: str,
        pmm_mean: np.ndarray,
        pmm_std: np.ndarray,
        hmm_mean: np.ndarray,
        hmm_std: np.ndarray,
    ) -> None:
        if not self.plot:
            return
        n_samples, trange, ax = self._open_figure(pmm_mean.shape[0])
        ax.plot(
            trange,
            hmm_mean,
            label="PMM simul, HMM filter and predict",
            color=COLOR_CYCLE[2],
            linewidth=1.0,
            linestyle="dashdot",
        )
        if self.with_2sigma:
            lower = hmm_mean[trange] - 2.0 * hmm_std
            upper = hmm_mean[trange] + 2.0 * hmm_std
            ax.fill_between(
                trange,
                lower,
                upper,
                alpha=0.1,
                color=COLOR_CYCLE[2],
                linewidth=0.5,
                label=r"$\pm 2 \sigma$",
            )

        ax.plot(
            trange,
            pmm_mean,
            label="PMM simul, filter and predict",
            color=COLOR_CYCLE[1],
            linewidth=1.0,
            linestyle="dashed",
        )
        if self.with_2sigma:
            lower = pmm_mean[trange] - 2.0 * pmm_std
            upper = pmm_mean[trange] + 2.0 * pmm_std
            ax.fill_between(
                trange,
                lower,
                upper,
                alpha=0.1,
                color=COLOR_CYCLE[1],
                linewidth=0.5,
                label=r"$\pm 2 \sigma$",
            )

        self._plot_k0_line(ax, trange, n_samples)
        title = f"Mean instantaneous MSE — n_exp={self.n_exp}"
        full_path = str(Path(self.plot_dir) / f"{tag}_{n_samples}_{self.start_predict_index}_{self.n_exp}.png")
        self._close_figure(ax, title, full_path)

    def plot_x(
        self,
        filename: str,
        title: str,
        tab_filter_predict: np.ndarray,
        mse_filter: float | None,
        mse_predict: float | None,
    ) -> None:
        if not self.plot:
            return
        x = tab_filter_predict[:, 0]
        # y = tab_filter_predict[:, 1]  # unused
        e_x = tab_filter_predict[:, 2]
        var_xx = tab_filter_predict[:, 3]

        n_samples, trange, ax = self._open_figure(tab_filter_predict.shape[0])

        ax.plot(
            trange,
            x[trange],
            label="Simulated x",
            color=COLOR_CYCLE[0],
            linewidth=1.0,
            linestyle="dashed",
        )
        ax.axhline(0.0, 0, 1, color="k", linewidth=0.5, linestyle="dashed")
        self._plot_k0_line(ax, trange, n_samples)

        filter_range = range(0, min(self.start_predict_index + 1, n_samples))
        ax.plot(
            filter_range,
            e_x[filter_range],
            label=r"$\mathrm{E}\left[X_n \left| \mathbf{y}_1^n \right.\right]$",
            color=COLOR_CYCLE[1],
            linewidth=1.0,
            linestyle="dotted",
        )
        if self.with_2sigma:
            lower = e_x[filter_range] - 2.0 * np.sqrt(var_xx[filter_range])
            upper = e_x[filter_range] + 2.0 * np.sqrt(var_xx[filter_range])
            ax.fill_between(
                filter_range,
                lower,
                upper,
                alpha=0.1,
                color=COLOR_CYCLE[1],
                linewidth=0.5,
                label=r"$\pm 2\sigma,\ \sigma^2 = \mathrm{Var}\left[X_n | \mathbf{y}_1^n\right]$",
            )
        if mse_filter is not None:
            text = f"MSE filter = {round(mse_filter, 3)}"
            ax.annotate(
                text,
                xy=(0.9, 0.1),
                xycoords="axes fraction",
                ha="center",
                color="#33FF42",
                bbox={"boxstyle": "square", "fc": "#5A5B5B", "ec": "#33FF42", "lw": 1},
            )

        if self.start_predict_index <= trange[-1]:
            predict_range = range(min(self.start_predict_index + 1, n_samples) - 1, n_samples)
            ax.plot(
                predict_range,
                e_x[predict_range],
                label=r"$\mathrm{E}\left[X_{n+k} \left| \mathbf{y}_1^n \right.\right]$",
                color=COLOR_CYCLE[2],
                linewidth=1.0,
                linestyle="dashdot",
            )
            mse_predict_text = "n/a" if mse_predict is None else f"{round(mse_predict, 3)}"
            text = f"MSE predict = {mse_predict_text}"
            ax.annotate(
                text,
                xy=(0.9, 1.0),
                xycoords="axes fraction",
                ha="center",
                color="#33FF42",
                bbox={"boxstyle": "square", "fc": "#5A5B5B", "ec": "#33FF42", "lw": 1},
            )
            if self.with_2sigma:
                lower = e_x[predict_range] - 2.0 * np.sqrt(var_xx[predict_range])
                upper = e_x[predict_range] + 2.0 * np.sqrt(var_xx[predict_range])
                ax.fill_between(
                    predict_range,
                    lower,
                    upper,
                    alpha=0.1,
                    color=COLOR_CYCLE[2],
                    linewidth=0.5,
                    label=(
                        r"$\pm 2\sigma,\ \sigma^2 = \mathrm{Var}"
                        r"\left[X_{n+k} | \mathbf{y}_1^n\right]$"
                    ),
                )

        full_path = str(Path(self.plot_dir) / filename)
        self._close_figure(ax, title, full_path)
