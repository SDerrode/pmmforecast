"""Tests for pmmforecast.analysis.grid_analysis.

The class can be instantiated either from a plain in-memory dict (cheap, used
in notebooks) or from the LZMA-compressed pickle dropped on disk by
``run_theoretical_error.py``. Both paths are exercised here.
"""

from __future__ import annotations

import lzma
import pickle
from pathlib import Path

from pmmforecast.analysis.grid_analysis import GridAnalysis
from pmmforecast.analysis.pmm_theoretical import FilterLimitQuadratic


def _toy_results() -> dict[int, dict]:
    """Two synthetic result dicts used as fixtures for the filters."""
    return {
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


class TestGridAnalysisInMemory:
    def test_len(self) -> None:
        assert len(GridAnalysis(_toy_results())) == 2

    def test_models_with_det_bbt_zero(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_det_bbt_zero()
        assert [k for k, _ in keys] == [0]

    def test_models_with_det_a_zero(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_det_a_zero()
        assert [k for k, _ in keys] == [1]

    def test_models_with_det_lambda_zero(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_det_lambda_zero()
        assert [k for k, _ in keys] == [1]

    def test_models_with_constant_filtering_mse(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_constant_filtering_mse()
        assert [k for k, _ in keys] == [1]

    def test_models_with_zero_filtering_mse(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_zero_filtering_mse(threshold=0.1)
        assert [k for k, _ in keys] == [0]

    def test_get_pmm_models(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_det_bbt_zero()
        assert ga.get_pmm_models(keys) == [(0.5, 0.3, 0.1, 0.2, 0.2)]

    def test_get_parameter_passes_through(self) -> None:
        ga = GridAnalysis(_toy_results())
        keys = ga.models_with_det_a_zero()
        assert ga.get_parameter(keys, "det_a_pmm") == [1e-20]


class TestGridAnalysisFromLzma:
    def test_round_trip(self, tmp_path: Path) -> None:
        # Lay out the directory structure expected by from_lzma:
        # <root>/lzma/listResultsTh_<grid>_<n>_<start>.lzma
        lzma_dir = tmp_path / "lzma"
        lzma_dir.mkdir()
        path = lzma_dir / "listResultsTh_3_10_5.lzma"
        with lzma.open(path, "wb") as handle:
            pickle.dump(_toy_results(), handle)

        import pytest as _pytest

        with _pytest.warns(UserWarning, match="pickle"):
            ga = GridAnalysis.from_lzma(
                tmp_path,
                grid_samples=3,
                n_samples=10,
                start_predict_index=5,
            )
        assert len(ga) == 2
        assert [k for k, _ in ga.models_with_det_bbt_zero()] == [0]
