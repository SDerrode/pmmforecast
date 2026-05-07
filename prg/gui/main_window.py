"""Main window of the pmmforecast GUI.

Organisation
============

* ``ParamGroup`` — group box exposing five ``QDoubleSpinBox`` widgets for
  ``(a, b, c, d, e)``, plus a status label that turns red on invalid tuples.
* ``RunGroup`` — group box with the run-time knobs (``n_samples``,
  ``start_predict_index``, ``n_exp``) and the action buttons; also hosts
  the :class:`QProgressBar` and the *Cancel* button used by long-running
  Monte-Carlo jobs.
* ``PlotPanel`` — embedded matplotlib canvas with three stacked axes
  (X trajectory, filter+predict MSE, theoretical MSE overlay).
* ``MonteCarloWorker`` (added in v0.8.0) — :class:`QObject` that runs the
  Monte-Carlo loop in a :class:`QThread`, emitting per-step ``progress``
  and a final ``finished`` carrying a :class:`NumericalResult`. The worker
  reads a single ``_cancelled`` flag set by the *Cancel* button to exit
  cleanly.
* ``MainWindow`` — wires the three groups together, owns the worker
  thread, toggles the UI's enabled/visible state on
  :meth:`MainWindow._set_running`.

The window only depends on ``PyQt6`` and ``matplotlib``; the math itself
is delegated to the core ``prg.classes`` package.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from prg.classes import (
    ParamPMM,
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


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


@dataclass
class NumericalResult:
    """Payload emitted by :class:`MonteCarloWorker` on successful completion."""

    n_exp: int
    pmm_mean_mse: np.ndarray
    hmm_mean_mse: np.ndarray
    x_traj: np.ndarray
    e_traj: np.ndarray
    th_pmm: np.ndarray
    th_hmm: np.ndarray
    start_predict_index: int
    pmm_mean: float
    hmm_mean: float


class MonteCarloWorker(QObject):
    """Run the Monte-Carlo loop in a :class:`QThread`.

    Signals
    -------
    progress(int)
        Emitted after each completed experiment with the count
        ``1 .. n_exp``. Receivers wire it to a :class:`QProgressBar`.
    finished(NumericalResult)
        Emitted exactly once when the run completes. After this the worker
        and its thread should be torn down by the caller.
    error(str)
        Emitted if the run is cancelled (carries the literal ``"cancelled
        by user"``) or an unexpected exception is caught. Mutually
        exclusive with ``finished``.

    Cancellation
    ------------
    Calling :meth:`cancel` flips a flag the worker checks at the top of
    every iteration; the next iteration emits ``error("cancelled by
    user")`` and returns. Threads are not killed mid-iteration: the
    granularity is one experiment.
    """

    progress = pyqtSignal(int)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        pmm_params: ParamPMM,
        hmm_params: ParamPMM,
        n_samples: int,
        start_predict_index: int,
        n_exp: int,
    ) -> None:
        super().__init__()
        self._pmm = pmm_params
        self._hmm = hmm_params
        self._n_samples = n_samples
        self._start = start_predict_index
        self._n_exp = n_exp
        self._cancelled = False

    def cancel(self) -> None:
        """Mark the worker for cancellation. Effective at the next
        iteration boundary; emits ``error('cancelled by user')`` and
        terminates."""
        self._cancelled = True

    def run(self) -> None:
        """Run the Monte-Carlo loop synchronously.

        When invoked through ``QThread.started`` (the canonical Qt
        pattern) this method executes on the worker thread; the unit
        tests call it directly to verify the signal sequence without
        spawning a thread.
        """
        try:
            pmm_mse_x = np.zeros(shape=(self._n_exp, self._n_samples))
            hmm_mse_x = np.zeros(shape=(self._n_exp, self._n_samples))

            for k in range(self._n_exp):
                if self._cancelled:
                    self.error.emit("cancelled by user")
                    return
                hmm_pred = PMMPredictor1D(
                    self._pmm,
                    self._hmm,
                    self._hmm,
                    self._n_samples,
                    self._start,
                )
                seed = hmm_pred.generate_new_seed()
                _, hmm_x, _ = hmm_pred.run(exp_id=k)
                hmm_mse_x[k] = hmm_x

                pmm_pred = PMMPredictor1D(
                    self._pmm,
                    self._pmm,
                    self._pmm,
                    self._n_samples,
                    self._start,
                )
                pmm_pred.set_seed(seed)
                _, pmm_x, _ = pmm_pred.run(exp_id=k)
                pmm_mse_x[k] = pmm_x

                self.progress.emit(k + 1)

            # One extra trajectory for display alongside the averaged MSE.
            flt = PMMFilter1D(self._pmm, self._pmm, self._n_samples)
            flt.generate_new_seed()
            tab = np.array([list(row[0:4]) for row in flt.filter_generator()])

            # Theoretical overlay.
            th_pmm_obj = TheoreticalMSE(self._pmm, self._n_samples, self._start)
            th_hmm_obj = TheoreticalMSE(self._hmm, self._n_samples, self._start)
            th_pmm, _ = th_pmm_obj.compute_th_mse_for_pmm()
            diff = th_pmm_obj.compute_instant_mse_diff(th_pmm_obj.compute_gamma() - th_hmm_obj.compute_gamma())
            th_hmm = th_pmm + diff

            self.finished.emit(
                NumericalResult(
                    n_exp=self._n_exp,
                    pmm_mean_mse=pmm_mse_x.mean(axis=0),
                    hmm_mean_mse=hmm_mse_x.mean(axis=0),
                    x_traj=tab[:, 0],
                    e_traj=tab[:, 2],
                    th_pmm=th_pmm,
                    th_hmm=th_hmm,
                    start_predict_index=self._start,
                    pmm_mean=float(pmm_mse_x.mean()),
                    hmm_mean=float(hmm_mse_x.mean()),
                )
            )
        except Exception as exc:
            _LOGGER.exception("MonteCarloWorker failed")
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------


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
        return (
            self._spin_boxes["a"].value(),
            self._spin_boxes["b"].value(),
            self._spin_boxes["c"].value(),
            self._spin_boxes["d"].value(),
            self._spin_boxes["e"].value(),
        )

    def set_tuple(self, t: tuple[float, float, float, float, float]) -> None:
        for c, v in zip("abcde", t, strict=False):
            self._spin_boxes[c].setValue(v)

    def set_status(self, text: str, *, ok: bool = True) -> None:
        colour = "#1a8c1a" if ok else "#a31a1a"
        self._status.setText(f"<span style='color:{colour}'>{text}</span>")


class RunGroup(QGroupBox):
    """``n_samples`` / ``start_predict_index`` / ``n_exp`` + action buttons.

    v0.8.0 adds a :class:`QProgressBar` and a *Cancel* button used by the
    Monte-Carlo worker. Both are hidden when no job is running.
    """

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

        # Progress + cancel: hidden until a Monte-Carlo job is launched.
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setVisible(False)
        layout.addWidget(self.progress_bar, 2, 1, 1, 4)
        layout.addWidget(self.btn_cancel, 2, 5, 1, 1)

        self.setLayout(layout)

    # ------------------------------------------------------------------ helpers

    def begin_progress(self, total: int) -> None:
        """Reveal and reset the progress widgets for a job of size ``total``."""
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.btn_cancel.setVisible(True)

    def end_progress(self) -> None:
        """Hide the progress widgets again."""
        self.progress_bar.setVisible(False)
        self.btn_cancel.setVisible(False)

    def set_running(self, running: bool) -> None:
        """Disable run / load / save buttons while a job is in flight."""
        for btn in (
            self.btn_theoretical,
            self.btn_numerical,
            self.btn_load,
            self.btn_save,
        ):
            btn.setEnabled(not running)


# ---------------------------------------------------------------------------
# Plot panel
# ---------------------------------------------------------------------------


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

    def _reset_axes(self, *axes: Any) -> None:
        """Clear and re-decorate the listed axes.

        With no arguments, clears all three axes (initial-state behaviour).
        Pass one or two axes to leave the other panels untouched — useful
        when only the bottom panel is being redrawn (``render_theoretical``)
        and we want to keep the X-trajectory and the filter MSE from the
        previous numerical run on screen.
        """
        targets: tuple[Any, ...] = axes or (self.ax_x, self.ax_filter, self.ax_th)
        decoration: dict[int, tuple[str, str]] = {
            id(self.ax_x): ("Trajectory", r"$X_n$ / $\hat X_n$"),
            id(self.ax_filter): ("Filter+predict MSE per step", "MSE"),
            id(self.ax_th): ("Theoretical MSE (closed form)", "MSE"),
        }
        for ax in targets:
            title, ylabel = decoration[id(ax)]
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
        # Only reset the theoretical axis — preserves any X-traj / filter
        # MSE drawn by an earlier numerical run.
        self._reset_axes(self.ax_th)
        self.ax_th.plot(th_mse_pmm, label="PMM", color="C0")
        self.ax_th.plot(th_mse_hmm, label="HMM", color="C1")
        self.ax_th.axvline(
            start_predict_index,
            color="m",
            linestyle="dashed",
            alpha=0.5,
        )
        self.ax_th.legend(fontsize=8)
        self.canvas.draw_idle()

    def render_numerical(self, result: NumericalResult) -> None:
        """Render a :class:`NumericalResult` produced by :class:`MonteCarloWorker`."""
        # Numerical run draws into all three axes — clear all.
        self._reset_axes()
        self.ax_x.plot(result.x_traj, label=r"$X_n$ (sim)", color="C2")
        self.ax_x.plot(result.e_traj, label=r"$\hat X_n$ (PMM)", color="C0", linestyle="dashed")
        self.ax_x.axvline(
            result.start_predict_index,
            color="m",
            linestyle="dashed",
            alpha=0.5,
        )
        self.ax_x.legend(fontsize=8)

        self.ax_filter.plot(result.pmm_mean_mse, label="PMM (mean)", color="C0")
        self.ax_filter.plot(result.hmm_mean_mse, label="HMM (mean)", color="C1")
        self.ax_filter.axvline(
            result.start_predict_index,
            color="m",
            linestyle="dashed",
            alpha=0.5,
        )
        self.ax_filter.legend(fontsize=8)

        self.ax_th.plot(result.th_pmm, label="PMM (theoretical)", color="C0")
        self.ax_th.plot(result.th_hmm, label="HMM (theoretical)", color="C1")
        self.ax_th.axvline(
            result.start_predict_index,
            color="m",
            linestyle="dashed",
            alpha=0.5,
        )
        self.ax_th.legend(fontsize=8)

        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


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

        # Worker / thread state, populated when on_numerical fires.
        self._worker: MonteCarloWorker | None = None
        self._thread: QThread | None = None

        self.run_group.btn_theoretical.clicked.connect(self.on_theoretical)
        self.run_group.btn_numerical.clicked.connect(self.on_numerical)
        self.run_group.btn_cancel.clicked.connect(self.on_cancel)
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
                    "model rejected at PMM/HMM construction",
                    ok=False,
                )
                return None
        except ParamPMMError as exc:
            self.param_group.set_status(f"invalid: {exc}", ok=False)
            return None
        self.param_group.set_status("model valid", ok=True)
        return pmm, hmm

    def _set_running(self, running: bool, total: int = 0) -> None:
        """Toggle UI state for an in-flight Monte-Carlo job."""
        self.run_group.set_running(running)
        if running:
            self.run_group.begin_progress(total)
        else:
            self.run_group.end_progress()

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
            diff = th_pmm.compute_instant_mse_diff(th_pmm.compute_gamma() - th_hmm.compute_gamma())
            mse_hmm = mse_pmm + diff
        except Exception as exc:
            self.status.showMessage(f"theoretical computation failed: {exc}")
            _LOGGER.exception("theoretical failed")
            return
        self.plot_panel.render_theoretical(mse_pmm, mse_hmm, start)
        self.status.showMessage(f"theoretical MSE @ last step: PMM={mse_pmm[-1]:.4f}  HMM={mse_hmm[-1]:.4f}")

    def on_numerical(self) -> None:
        if self._worker is not None:
            self.status.showMessage("a numerical job is already running; click Cancel first")
            return
        pair = self._validate_model()
        if pair is None:
            return
        pmm, hmm = pair
        n_samples = self.run_group.n_samples.value()
        start = self.run_group.start_predict_index.value()
        n_exp = self.run_group.n_exp.value()

        worker = MonteCarloWorker(pmm, hmm, n_samples, start, n_exp)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_numerical_done)
        worker.error.connect(self._on_error)
        # Tear-down chain: worker.finished/error -> thread.quit -> thread.deleteLater
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.error.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)

        self._worker = worker
        self._thread = thread
        self._set_running(True, total=n_exp)
        self.status.showMessage(f"running Monte-Carlo: n_exp={n_exp}, n_samples={n_samples}")
        thread.start()

    def on_cancel(self) -> None:
        """Request cancellation of the in-flight Monte-Carlo job."""
        if self._worker is None:
            return
        self._worker.cancel()
        self.status.showMessage("cancellation requested — finishing current iteration…")

    def _on_progress(self, count: int) -> None:
        self.run_group.progress_bar.setValue(count)

    def _on_numerical_done(self, result: NumericalResult) -> None:
        self.plot_panel.render_numerical(result)
        self.status.showMessage(
            f"numerical n_exp={result.n_exp}  mean PMM MSE={result.pmm_mean:.4f}  mean HMM MSE={result.hmm_mean:.4f}"
        )

    def _on_error(self, message: str) -> None:
        self.status.showMessage(f"numerical run: {message}")

    def _on_thread_finished(self) -> None:
        """Reset the UI once the worker thread has fully torn down."""
        self._worker = None
        self._thread = None
        self._set_running(False)

    def on_load_toml(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load session TOML",
            "",
            "TOML files (*.toml);;All files (*)",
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
            self,
            "Save session TOML",
            "session.toml",
            "TOML files (*.toml)",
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
