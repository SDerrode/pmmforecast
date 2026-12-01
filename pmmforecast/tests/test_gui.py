"""Smoke tests for the optional GUI module.

The tests are skipped when the ``[gui]`` extras are not installed (no
``PyQt6``); when they are, we exercise the off-screen Qt platform plugin
to instantiate the window without opening a display.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PyQt6")

# Force the off-screen Qt platform *before* anything Qt loads.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib as mpl

mpl.use("Agg")

from PyQt6.QtWidgets import QApplication

from pmmforecast.classes import check_th_pmm_hmm
from pmmforecast.gui.main_window import (
    MainWindow,
    MonteCarloWorker,
    NumericalResult,
    ParamGroup,
    PlotPanel,
    RunGroup,
    configure_matplotlib_backend,
)
from pmmforecast.utils.config import SessionConfig


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_configure_matplotlib_backend_is_idempotent() -> None:
    configure_matplotlib_backend()
    configure_matplotlib_backend()


def test_param_group_round_trip(qapp) -> None:
    pg = ParamGroup((0.1, 0.2, 0.3, 0.4, 0.5))
    assert pg.get_tuple() == (0.1, 0.2, 0.3, 0.4, 0.5)
    pg.set_tuple((0.6, 0.7, 0.8, 0.9, 0.95))
    assert pg.get_tuple() == (0.6, 0.7, 0.8, 0.9, 0.95)


def test_run_group_uses_session_defaults(qapp) -> None:
    session = SessionConfig()
    session.simulation.n_samples = 77
    session.predictor.start_predict_index = 33
    session.simulation.n_exp = 5
    rg = RunGroup(session)
    assert rg.n_samples.value() == 77
    assert rg.start_predict_index.value() == 33
    assert rg.n_exp.value() == 5


def test_plot_panel_has_three_axes(qapp) -> None:
    panel = PlotPanel()
    assert panel.figure is not None
    # Three subplots laid out vertically.
    assert len(panel.figure.axes) == 3


def test_main_window_constructs(qapp) -> None:
    window = MainWindow()
    # Sanity: the central widget contains the three groups.
    central = window.centralWidget()
    assert central is not None


def test_main_window_theoretical_button(qapp) -> None:
    """Click the Theoretical button on a known-valid model — no exception."""
    window = MainWindow()
    window.param_group.set_tuple(
        (
            0.5454545454545454,
            0.2727272727272727,
            0.09090909090909091,
            0.9090909090909092,
            0.9090909090909092,
        )
    )
    window.run_group.n_samples.setValue(20)
    window.run_group.start_predict_index.setValue(10)
    window.on_theoretical()
    # Status bar should have been updated to show finite MSE values.
    msg = window.status.currentMessage()
    assert "PMM=" in msg and "HMM=" in msg


def test_main_window_invalid_model_status(qapp) -> None:
    window = MainWindow()
    window.param_group.set_tuple((0.5, 1.0, 0.1, 0.2, 0.2))  # b=1 → invalid
    window.on_theoretical()
    # Status label on the param group must mark the model invalid.
    text = window.param_group._status.text()
    assert "invalid" in text.lower() or "rejected" in text.lower()


# ---------------------------------------------------------------------------
# v0.8.0 — MonteCarloWorker
# ---------------------------------------------------------------------------


_VALID_TUPLE = (
    0.5454545454545454,
    0.2727272727272727,
    0.09090909090909091,
    0.9090909090909092,
    0.9090909090909092,
)


def test_worker_run_synchronously_emits_progress_then_finished(qapp) -> None:
    """Worker.run() in synchronous mode emits one progress per iteration
    and exactly one finished signal (and no error)."""
    pmm, hmm = check_th_pmm_hmm(*_VALID_TUPLE)
    assert pmm is not None and hmm is not None
    n_exp = 4
    worker = MonteCarloWorker(pmm, hmm, n_samples=10, start_predict_index=4, n_exp=n_exp)

    progress_values: list[int] = []
    finished_results: list[NumericalResult] = []
    error_messages: list[str] = []
    worker.progress.connect(progress_values.append)
    worker.finished.connect(finished_results.append)
    worker.error.connect(error_messages.append)

    worker.run()

    assert progress_values == [1, 2, 3, 4]
    assert len(finished_results) == 1
    assert error_messages == []
    result = finished_results[0]
    assert isinstance(result, NumericalResult)
    assert result.n_exp == n_exp
    assert result.pmm_mean_mse.shape == (10,)
    assert result.hmm_mean_mse.shape == (10,)
    assert result.start_predict_index == 4


def test_worker_cancel_flag_terminates_loop(qapp) -> None:
    """Calling cancel() before run() emits error('cancelled by user') on
    the very first iteration without any progress signal."""
    pmm, hmm = check_th_pmm_hmm(*_VALID_TUPLE)
    assert pmm is not None and hmm is not None
    worker = MonteCarloWorker(pmm, hmm, n_samples=10, start_predict_index=4, n_exp=5)
    worker.cancel()
    progress_values: list[int] = []
    finished_results: list[NumericalResult] = []
    error_messages: list[str] = []
    worker.progress.connect(progress_values.append)
    worker.finished.connect(finished_results.append)
    worker.error.connect(error_messages.append)

    worker.run()

    assert progress_values == []
    assert finished_results == []
    assert error_messages == ["cancelled by user"]


def test_run_group_progress_widgets_are_hidden_initially(qapp) -> None:
    rg = RunGroup(SessionConfig())
    assert not rg.progress_bar.isVisible()
    assert not rg.btn_cancel.isVisible()


def test_run_group_set_running_disables_buttons(qapp) -> None:
    rg = RunGroup(SessionConfig())
    rg.set_running(True)
    for btn in (rg.btn_theoretical, rg.btn_numerical, rg.btn_load, rg.btn_save):
        assert not btn.isEnabled()
    rg.set_running(False)
    for btn in (rg.btn_theoretical, rg.btn_numerical, rg.btn_load, rg.btn_save):
        assert btn.isEnabled()


def test_run_group_begin_progress_sets_range(qapp) -> None:
    rg = RunGroup(SessionConfig())
    rg.begin_progress(total=42)
    assert rg.progress_bar.maximum() == 42
    assert rg.progress_bar.value() == 0
    rg.end_progress()
