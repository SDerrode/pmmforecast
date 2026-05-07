"""In-process tests for the four CLI ``_run(session)`` helpers.

The corresponding ``main()`` entry points are subprocess-tested in
``test_cli.py`` (slow, exercises argparse + entry point). The helpers here
take a ready-made :class:`~prg.utils.config.SessionConfig` and return —
no subprocess, no argparse — so they're cheap and let coverage see the
business logic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prg.run_filter import _run as run_filter
from prg.run_predictor import _run as run_predictor
from prg.run_simulator import _run as run_simulator
from prg.run_theoretical_error import _run as run_theoretical_error
from prg.utils.config import SessionConfig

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
