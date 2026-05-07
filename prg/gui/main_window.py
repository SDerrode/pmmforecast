"""Main window of the pmmforecast GUI.

Organisation
============

* ``ParamGroup`` — group box exposing five ``QDoubleSpinBox`` widgets for
  ``(a, b, c, d, e)``, plus a status label that turns red on invalid tuples.
* ``RunGroup`` — group box with the run-time knobs (``n_samples``,
  ``start_predict_index``, ``n_exp``) and the action buttons.
* ``PlotPanel`` — embedded matplotlib canvas with three stacked axes
  (X trajectory, filter+predict MSE, theoretical MSE overlay).
* ``MainWindow`` — wires the groups together and runs the closed-form
  recursions / Monte-Carlo experiments on demand.

The window only depends on ``PyQt6`` and ``matplotlib``; the math itself
is delegated to the core ``prg.classes`` package.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from prg.classes import (
    PMMFilter1D,
    PMMPredictor1D,
    TheoreticalMSE,
    check_th_pmm_hmm,
)
from prg.utils import (
    SessionConfig,
    load_session,
    save_session,
)
from prg.utils.exceptions import ConfigError, ParamPMMError
from prg.utils.log import get_logger

_LOGGER = get_logger(__name__)


class ParamGroup(QGroupBox):
    """Five ``QDoubleSpinBox`` widgets for ``(a, b, c, d, e)`` + status."""

    def __init__(self, defaults: tuple[float, float, float, float, float]) -> None:
        super().__init__("Model parameters (a, b, c, d, e)")
        layout = QGridLayout()
        self._spin_boxes: dict[str, QDoubleSpinBox] = {}
        for col, (name, value) in enumerate(zip("abcde", defaults, strict=False)):
            label = QLabel(name)
            spin = QDoubleSpinBox()
            spin.setDecimals(6)
            spin.setRange(-2.0, 2.0)
            spin.setSingleStep(0.05)
            spin.setValue(value)
            layout.addWidget(label, 0, col)
            layout.addWidget(spin, 1, col)
            self._spin_boxes[name] = spin
        self._status = QLabel("status: ready")
        layout.addWidget(self._status, 2, 0, 1, 5)
        self.setLayout(layout)

    def get_tuple(self) -> tuple[float, float, float, float, float]:
        return tuple(self._spin_boxes[c].value() for c in "abcde")  # type: ignore[return-value]

    def set_tuple(self, t: tuple[float, float, float, float, float]) -> None:
        for c, v in zip("abcde", t, strict=False):
            self._spin_boxes[c].setValue(v)

    def set_status(self, text: str, *, ok: bool = True) -> None:
        colour = "#1a8c1a" if ok else "#a31a1a"
        self._status.setText(f"<span style='color:{colour}'>{text}</span>")


class RunGroup(QGroupBox):
    """``n_samples`` / ``start_predict_index`` / ``n_exp`` + action buttons."""

    def __init__(self, defaults: SessionConfig) -> None:
        super().__init__("Run config")
        layout = QGridLayout()

        layout.addWidget(QLabel("n_samples"), 0, 0)
        self.n_samples = QSpinBox()
        self.n_samples.setRange(2, 100_000)
        self.n_samples.setValue(defaults.simulation.n_samples)
        layout.addWidget(self.n_samples, 0, 1)

        layout.addWidget(QLabel("start_predict_index"), 0, 2)
        self.start_predict_index = QSpinBox()
        self.start_predict_index.setRange(0, 100_000)
        self.start_predict_index.setValue(defaults.predictor.start_predict_index)
        layout.addWidget(self.start_predict_index, 0, 3)

        layout.addWidget(QLabel("n_exp"), 0, 4)
        self.n_exp = QSpinBox()
        self.n_exp.setRange(1, 10_000)
        self.n_exp.setValue(defaults.simulation.n_exp)
        layout.addWidget(self.n_exp, 0, 5)

        self.btn_theoretical = QPushButton("Theoretical (closed-form)")
        self.btn_numerical = QPushButton("Numerical (Monte-Carlo)")
        self.btn_load = QPushButton("Load TOML")
        self.btn_save = QPushButton("Save TOML")
        for col, btn in enumerate(
            (self.btn_theoretical, self.btn_numerical, self.btn_load, self.btn_save),
        ):
            layout.addWidget(btn, 1, col + 1, 1, 1)

        self.setLayout(layout)


class PlotPanel(QWidget):
    """Three-axes matplotlib canvas embedded in a Qt widget."""

    def __init__(self) -> None:
        super().__init__()
        self.figure = Figure(figsize=(8, 6), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)
        self.ax_x = self.figure.add_subplot(3, 1, 1)
        self.ax_filter = self.figure.add_subplot(3, 1, 2)
        self.ax_th = self.figure.add_subplot(3, 1, 3)
        self._reset_axes()

    def _reset_axes(self) -> None:
        for ax, title, ylabel in (
            (self.ax_x, "Trajectory", r"$X_n$ / $\hat X_n$"),
            (self.ax_filter, "Filter+predict MSE per step", "MSE"),
            (self.ax_th, "Theoretical MSE (closed form)", "MSE"),
        ):
            ax.clear()
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("n")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        self.canvas.draw_idle()

    def render_theoretical(
        self,
        th_mse_pmm: np.ndarray,
        th_mse_hmm: np.ndarray,
        start_predict_index: int,
    ) -> None:
        self._reset_axes()
        self.ax_th.plot(th_mse_pmm, label="PMM", color="C0")
        self.ax_th.plot(th_mse_hmm, label="HMM", color="C1")
        self.ax_th.axvline(
            start_predict_index, color="m", linestyle="dashed", alpha=0.5,
        )
        self.ax_th.legend(fontsize=8)
        self.canvas.draw_idle()

    def render_numerical(
        self,
        x_traj: np.ndarray,
        e_traj: np.ndarray,
        pmm_mean_mse: np.ndarray,
        hmm_mean_mse: np.ndarray,
        th_mse_pmm: np.ndarray | None,
        th_mse_hmm: np.ndarray | None,
        start_predict_index: int,
    ) -> None:
        self._reset_axes()
        self.ax_x.plot(x_traj, label=r"$X_n$ (sim)", color="C2")
        self.ax_x.plot(e_traj, label=r"$\hat X_n$ (PMM)", color="C0", linestyle="dashed")
        self.ax_x.axvline(
            start_predict_index, color="m", linestyle="dashed", alpha=0.5,
        )
        self.ax_x.legend(fontsize=8)

        self.ax_filter.plot(pmm_mean_mse, label="PMM (mean)", color="C0")
        self.ax_filter.plot(hmm_mean_mse, label="HMM (mean)", color="C1")
        self.ax_filter.axvline(
            start_predict_index, color="m", linestyle="dashed", alpha=0.5,
        )
        self.ax_filter.legend(fontsize=8)

        if th_mse_pmm is not None:
            self.ax_th.plot(th_mse_pmm, label="PMM (theoretical)", color="C0")
        if th_mse_hmm is not None:
            self.ax_th.plot(th_mse_hmm, label="HMM (theoretical)", color="C1")
        self.ax_th.axvline(
            start_predict_index, color="m", linestyle="dashed", alpha=0.5,
        )
        self.ax_th.legend(fontsize=8)

        self.canvas.draw_idle()


class MainWindow(QMainWindow):
    """Top-level window — wires the three groups together."""

    def __init__(self, session: SessionConfig | None = None) -> None:
        super().__init__()
        self.setWindowTitle("pmmforecast — interactive PMM/HMM exploration")
        session = session or SessionConfig()

        self.param_group = ParamGroup(session.model.as_tuple())
        self.run_group = RunGroup(session)
        self.plot_panel = PlotPanel()

        central = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(self.param_group)
        layout.addWidget(self.run_group)
        layout.addWidget(self.plot_panel)
        central.setLayout(layout)
        self.setCentralWidget(central)

        status_bar = self.statusBar()
        assert status_bar is not None  # QMainWindow always has one
        self.status: QStatusBar = status_bar
        self.status.showMessage("ready")

        self.run_group.btn_theoretical.clicked.connect(self.on_theoretical)
        self.run_group.btn_numerical.clicked.connect(self.on_numerical)
        self.run_group.btn_load.clicked.connect(self.on_load_toml)
        self.run_group.btn_save.clicked.connect(self.on_save_toml)

    # ---------------------------------------------------------------- helpers

    def _validate_model(self) -> tuple[Any, Any] | None:
        """Try to build (PMM, HMM); update status; return the pair or None."""
        tup = self.param_group.get_tuple()
        try:
            pmm, hmm = check_th_pmm_hmm(*tup)
            if pmm is None or hmm is None:
                self.param_group.set_status(
                    "model rejected at PMM/HMM construction", ok=False,
                )
                return None
        except ParamPMMError as exc:
            self.param_group.set_status(f"invalid: {exc}", ok=False)
            return None
        self.param_group.set_status("model valid", ok=True)
        return pmm, hmm

    # ---------------------------------------------------------------- actions

    def on_theoretical(self) -> None:
        pair = self._validate_model()
        if pair is None:
            return
        pmm, hmm = pair
        n_samples = self.run_group.n_samples.value()
        start = self.run_group.start_predict_index.value()
        try:
            th_pmm = TheoreticalMSE(pmm, n_samples, start)
            th_hmm = TheoreticalMSE(hmm, n_samples, start)
            mse_pmm, _ = th_pmm.compute_th_mse_for_pmm()
            diff = th_pmm.compute_instant_mse_diff(
                th_pmm.compute_gamma() - th_hmm.compute_gamma()
            )
            mse_hmm = mse_pmm + diff
        except Exception as exc:
            self.status.showMessage(f"theoretical computation failed: {exc}")
            _LOGGER.exception("theoretical failed")
            return
        self.plot_panel.render_theoretical(mse_pmm, mse_hmm, start)
        self.status.showMessage(
            f"theoretical MSE @ last step: PMM={mse_pmm[-1]:.4f}  HMM={mse_hmm[-1]:.4f}"
        )

    def on_numerical(self) -> None:
        pair = self._validate_model()
        if pair is None:
            return
        pmm, hmm = pair
        n_samples = self.run_group.n_samples.value()
        start = self.run_group.start_predict_index.value()
        n_exp = self.run_group.n_exp.value()

        try:
            # Monte-Carlo loop in the GUI thread; for big n_exp the user
            # should expect a brief freeze. We trade simplicity for
            # Qt threading hassle here.
            pmm_mse_x = np.zeros(shape=(n_exp, n_samples))
            hmm_mse_x = np.zeros(shape=(n_exp, n_samples))

            for k in range(n_exp):
                hmm_pred = PMMPredictor1D(pmm, hmm, hmm, n_samples, start)
                seed = hmm_pred.generate_new_seed()
                _, hmm_x, _ = hmm_pred.run(exp_id=k)
                hmm_mse_x[k] = hmm_x

                pmm_pred = PMMPredictor1D(pmm, pmm, pmm, n_samples, start)
                pmm_pred.set_seed(seed)
                _, pmm_x, _ = pmm_pred.run(exp_id=k)
                pmm_mse_x[k] = pmm_x

            # Pick one trajectory to display: just run the filter once with a
            # fresh seed so the canvas shows recognisable, single-trajectory
            # X / hat-X curves alongside the averaged MSE.
            flt = PMMFilter1D(pmm, pmm, n_samples)
            flt.generate_new_seed()
            tab = np.array([list(t[0:4]) for t in flt.filter_generator()])
            x_traj_last = tab[:, 0]
            e_traj_last = tab[:, 2]

            # Theoretical overlay.
            th_pmm_obj = TheoreticalMSE(pmm, n_samples, start)
            th_hmm_obj = TheoreticalMSE(hmm, n_samples, start)
            th_pmm, _ = th_pmm_obj.compute_th_mse_for_pmm()
            diff = th_pmm_obj.compute_instant_mse_diff(
                th_pmm_obj.compute_gamma() - th_hmm_obj.compute_gamma()
            )
            th_hmm = th_pmm + diff
        except Exception as exc:
            self.status.showMessage(f"numerical experiment failed: {exc}")
            _LOGGER.exception("numerical failed")
            return

        self.plot_panel.render_numerical(
            x_traj_last, e_traj_last,
            pmm_mse_x.mean(axis=0), hmm_mse_x.mean(axis=0),
            th_pmm, th_hmm, start,
        )
        self.status.showMessage(
            f"numerical n_exp={n_exp}  mean PMM MSE={pmm_mse_x.mean():.4f}  "
            f"mean HMM MSE={hmm_mse_x.mean():.4f}"
        )

    def on_load_toml(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load session TOML", "", "TOML files (*.toml);;All files (*)",
        )
        if not path:
            return
        try:
            session = load_session(path)
        except ConfigError as exc:
            self.status.showMessage(f"load failed: {exc}")
            return
        self.param_group.set_tuple(session.model.as_tuple())
        self.run_group.n_samples.setValue(session.simulation.n_samples)
        self.run_group.start_predict_index.setValue(session.predictor.start_predict_index)
        self.run_group.n_exp.setValue(session.simulation.n_exp)
        self.status.showMessage(f"loaded {Path(path).name}")

    def on_save_toml(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save session TOML", "session.toml", "TOML files (*.toml)",
        )
        if not path:
            return
        a, b, c, d, e = self.param_group.get_tuple()
        session = SessionConfig()
        session.model.a, session.model.b = a, b
        session.model.c, session.model.d, session.model.e = c, d, e
        session.simulation.n_samples = self.run_group.n_samples.value()
        session.simulation.n_exp = self.run_group.n_exp.value()
        session.predictor.start_predict_index = self.run_group.start_predict_index.value()
        save_session(session, path)
        self.status.showMessage(f"saved to {Path(path).name}")


# Tell matplotlib to use the Qt backend when this module is imported.
def configure_matplotlib_backend() -> None:
    """Force matplotlib to use ``QtAgg``.

    Idempotent: called from :mod:`prg.gui.__main__` before ``QApplication``
    is created. Safe to call from a notebook too.
    """
    import matplotlib as mpl

    mpl.use("QtAgg", force=False)
