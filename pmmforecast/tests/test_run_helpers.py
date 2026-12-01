"""In-process tests for the four CLI ``_run(session)`` helpers.

The corresponding ``main()`` entry points are subprocess-tested in
``test_cli.py`` (slow, exercises argparse + entry point). The helpers here
take a ready-made :class:`~pmmforecast.utils.config.SessionConfig` and return —
no subprocess, no argparse — so they're cheap and let coverage see the
business logic.
"""

from __future__ import annotations

import logging
import lzma
import pickle
from pathlib import Path

import numpy as np
import pytest

from pmmforecast.analysis.grid_analysis import GridAnalysis
from pmmforecast.analysis.pmm_theoretical import FilterLimitQuadratic
from pmmforecast.run_filter import _run as run_filter
from pmmforecast.run_grid_analysis import ALL_FILTERS
from pmmforecast.run_grid_analysis import _run as run_grid_analysis
from pmmforecast.run_predictor import _run as run_predictor
from pmmforecast.run_simulator import _run as run_simulator
from pmmforecast.run_theoretical_error import _run as run_theoretical_error
from pmmforecast.utils.config import SessionConfig

_VALID_TUPLE = (
    0.5454545454545454,
    0.2727272727272727,
    0.09090909090909091,
    0.9090909090909092,
    0.9090909090909092,
)


def _session(
    *,
    n_samples: int = 6,
    n_exp: int = 2,
    start_predict_index: int = 3,
    grid_samples: int = 0,
    repobase: str = "/tmp/pmmf-test",
    plot: bool = False,
) -> SessionConfig:
    s = SessionConfig()
    s.model.a, s.model.b = _VALID_TUPLE[0], _VALID_TUPLE[1]
    s.model.c, s.model.d, s.model.e = _VALID_TUPLE[2], _VALID_TUPLE[3], _VALID_TUPLE[4]
    s.simulation.n_samples = n_samples
    s.simulation.n_exp = n_exp
    s.predictor.start_predict_index = start_predict_index
    s.theoretical.grid_samples = grid_samples
    s.output.repobase = repobase
    s.output.plot = plot
    return s


# ---------------------------------------------------------------------------
# run_simulator._run
# ---------------------------------------------------------------------------


class TestRunSimulator:
    def test_returns_finite_means(self, tmp_path: Path) -> None:
        mean_x, mean_y = run_simulator(_session(n_samples=200, n_exp=2, repobase=str(tmp_path)))
        assert np.isfinite(mean_x) and np.isfinite(mean_y)

    def test_invalid_model_raises_systemexit(self, tmp_path: Path) -> None:
        s = _session(n_samples=10, n_exp=1, repobase=str(tmp_path))
        s.model.b = 1.0  # invalid: b = ±1 → ParamPMMError → SystemExit
        with pytest.raises(SystemExit):
            run_simulator(s)


# ---------------------------------------------------------------------------
# run_filter._run
# ---------------------------------------------------------------------------


class TestRunFilter:
    def test_returns_pmm_hmm_means(self, tmp_path: Path) -> None:
        mean_pmm, mean_hmm = run_filter(_session(n_samples=8, n_exp=2, repobase=str(tmp_path)))
        assert mean_pmm >= 0
        assert mean_hmm >= 0

    def test_n_samples_zero_raises(self, tmp_path: Path) -> None:
        s = _session(repobase=str(tmp_path))
        s.simulation.n_samples = 0
        with pytest.raises(SystemExit):
            run_filter(s)

    def test_invalid_model_raises(self, tmp_path: Path) -> None:
        s = _session(repobase=str(tmp_path))
        s.model.b = 1.0
        with pytest.raises(SystemExit):
            run_filter(s)


# ---------------------------------------------------------------------------
# run_predictor._run
# ---------------------------------------------------------------------------


class TestRunPredictor:
    def test_writes_npy_bundle(self, tmp_path: Path) -> None:
        # n_exp >= 2 is required for the helper to write the bundle.
        s = _session(n_samples=10, n_exp=2, start_predict_index=4, repobase=str(tmp_path))
        result_path = run_predictor(s)
        assert result_path is not None
        assert result_path.is_file()
        assert result_path.stat().st_size > 0

    def test_single_run_returns_none(self, tmp_path: Path) -> None:
        s = _session(n_samples=10, n_exp=1, start_predict_index=4, repobase=str(tmp_path))
        assert run_predictor(s) is None

    def test_negative_start_raises(self, tmp_path: Path) -> None:
        s = _session(n_samples=10, n_exp=2, repobase=str(tmp_path))
        s.predictor.start_predict_index = -1
        with pytest.raises(SystemExit):
            run_predictor(s)


# ---------------------------------------------------------------------------
# run_theoretical_error._run
# ---------------------------------------------------------------------------


class TestRunTheoreticalError:
    def test_writes_lzma_pickle(self, tmp_path: Path, monkeypatch) -> None:
        # The helper writes ``lzma/listResultsTh_*.lzma`` relative to CWD.
        # Move CWD into tmp_path so the test cleans up.
        monkeypatch.chdir(tmp_path)
        s = _session(n_samples=8, start_predict_index=4, grid_samples=0, repobase=str(tmp_path))
        result_path = run_theoretical_error(s)
        assert result_path.is_file()
        assert result_path.parent.name == "lzma"
        assert result_path.suffix == ".lzma"

    def test_invalid_model_raises(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        s = _session(n_samples=8, start_predict_index=4, repobase=str(tmp_path))
        s.model.b = 1.0
        with pytest.raises(SystemExit):
            run_theoretical_error(s)


# ---------------------------------------------------------------------------
# run_grid_analysis._run
# ---------------------------------------------------------------------------


def _toy_grid(tmp_path: Path) -> GridAnalysis:
    """Build a small grid + matching lzma file for the run_grid tests."""
    results = {
        0: {
            "tuple_param_pmm": (0.5, 0.3, 0.1, 0.2, 0.2),
            "det_bbt_pmm": 1e-20,
            "det_gamma_pmm": 0.5,
            "det_a_pmm": 0.4,
            "det_lambda_pmm": 0.6,
            "filter_limit_pmm": FilterLimitQuadratic(o=0, p=0, q=0, delta=0, l1=0.0, l2=0.5),
            "sigma_12345_equal": False,
            "last_th_filter_pmm": 0.05,
            "last_th_predict_pmm": 0.95,
        },
        1: {
            "tuple_param_pmm": (0.7, 0.1, 0.05, 0.1, 0.1),
            "det_bbt_pmm": 0.2,
            "det_gamma_pmm": 0.3,
            "det_a_pmm": 1e-20,
            "det_lambda_pmm": 1e-20,
            "filter_limit_pmm": FilterLimitQuadratic(o=0, p=0, q=0, delta=0, l1=1.5, l2=1.5),
            "sigma_12345_equal": True,
            "last_th_filter_pmm": 0.5,
            "last_th_predict_pmm": 0.5,
        },
    }
    lzma_dir = tmp_path / "lzma"
    lzma_dir.mkdir()
    path = lzma_dir / "listResultsTh_2_5_2.lzma"
    with lzma.open(path, "wb") as handle:
        pickle.dump(results, handle)
    return GridAnalysis(results)


class _CapturingHandler(logging.Handler):
    """Tiny logging handler that captures records into a list.

    Bypasses pytest's ``caplog`` because ``setup_logging`` sets
    ``propagate=False`` on the ``pmmforecast`` logger, which prevents the
    records from reaching the root logger that caplog hooks. Attaches
    directly to the ``pmmforecast`` logger so we capture them at the
    source. Used as a context manager — also forces the package logger to
    ``DEBUG`` while active so the level filter doesn't drop records when
    the test runs without a prior ``setup_logging`` call.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []
        self._saved_level: int | None = None

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def __enter__(self) -> _CapturingHandler:
        pkg = logging.getLogger("pmmforecast")
        self._saved_level = pkg.level
        pkg.setLevel(logging.DEBUG)
        pkg.addHandler(self)
        return self

    def __exit__(self, *exc_info: object) -> None:
        pkg = logging.getLogger("pmmforecast")
        pkg.removeHandler(self)
        if self._saved_level is not None:
            pkg.setLevel(self._saved_level)

    @property
    def messages(self) -> list[str]:
        return [rec.getMessage() for rec in self.records]


class TestRunGridAnalysis:
    def test_runs_all_filters(self, tmp_path: Path) -> None:
        grid = _toy_grid(tmp_path)
        with _CapturingHandler() as cap:
            run_grid_analysis(grid, filters=ALL_FILTERS, threshold=0.05, tol=1e-7)
        # Each filter logs an "########## filter=<name> — ..." header.
        # print(f"DEBUG records: {len(cap.records)}, messages: {cap.messages[:3]}")
        for name in ALL_FILTERS:
            assert any(f"filter={name}" in m for m in cap.messages), f"filter={name} not in {cap.messages}"

    def test_runs_single_filter(self, tmp_path: Path) -> None:
        grid = _toy_grid(tmp_path)
        with _CapturingHandler() as cap:
            run_grid_analysis(grid, filters=("det_a_zero",), threshold=0.05, tol=1e-7)
        headers = [m for m in cap.messages if "filter=" in m]
        assert len(headers) == 1
        assert "det_a_zero" in headers[0]

    def test_unknown_filter_raises(self, tmp_path: Path) -> None:
        grid = _toy_grid(tmp_path)
        with pytest.raises(SystemExit):
            run_grid_analysis(grid, filters=("bogus_filter",), threshold=0.05, tol=1e-7)
