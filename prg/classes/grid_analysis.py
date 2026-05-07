"""Read and analyse grid-scan results saved by the theoretical-error sweep.

Loads a pickled-then-LZMA-compressed dictionary produced by
:mod:`prg.run_theoretical_error` (when invoked with ``--grid-samples > 0``)
and exposes filters by determinant, MSE asymptote, etc.
"""

from __future__ import annotations

import lzma
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from prg.utils.parser import EPS


class GridAnalysis:
    """Inspect a grid scan of theoretical PMM/HMM results."""

    def __init__(
        self, root: str, grid_samples: int, n_samples: int, start_predict_index: int,
    ) -> None:
        self.root = root
        self.grid_samples = grid_samples

        lzma_dir = (Path(root) / "lzma").resolve()
        filename = (
            lzma_dir
            / f"listResultsTh_{grid_samples}_{n_samples}_{start_predict_index}.lzma"
        )
        with lzma.open(filename, "rb") as handle:
            self._results: dict = pickle.load(handle)

    # ------------------------------------------------------------------ basic accessors

    def get_pmm_models(self, keys: Sequence[tuple[int, Any]]) -> list[tuple]:
        return [self._results[exp_id]["tuple_param_pmm"] for exp_id, _ in keys]

    def get_parameter(
        self, keys: Sequence[tuple[int, Any]], param: str,
    ) -> list[Any]:
        return [self._results[exp_id][param] for exp_id, _ in keys]

    # ------------------------------------------------------------------ filters

    def models_with_det_bbt_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_BBt_PMM"]) for k, v in self._results.items()
            if v["det_BBt_PMM"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_det_gamma_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_Gamma_PMM"]) for k, v in self._results.items()
            if v["det_Gamma_PMM"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_det_a_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_A_PMM"]) for k, v in self._results.items()
            if v["det_A_PMM"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_det_lambda_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_Lambda_PMM"]) for k, v in self._results.items()
            if v["det_Lambda_PMM"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_l1_or_l2_zero(self, tol: float = 1e-7) -> list[tuple[int, tuple]]:
        out = []
        for k, v in self._results.items():
            limit = v["filter_limit_pmm"]
            l_1, l_2 = limit[4], limit[5]
            if abs(l_1) < tol or abs(l_2) < tol:
                out.append((k, limit))
        return out

    def models_with_constant_filtering_mse(self) -> list[tuple[int, bool]]:
        return [
            (k, v["sigma_12345_equal"]) for k, v in self._results.items()
            if v["sigma_12345_equal"]
        ]

    def models_with_zero_filtering_mse(self, threshold: float) -> list[tuple[int, float]]:
        out = [
            (k, v["last_th_filter_pmm"]) for k, v in self._results.items()
            if v["last_th_filter_pmm"] < threshold
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_non_one_prediction_mse(self, threshold: float) -> list[tuple[int, float]]:
        out = [
            (k, v["last_th_predict_pmm"]) for k, v in self._results.items()
            if v["last_th_predict_pmm"] < threshold
        ]
        return sorted(out, key=lambda x: x[1])
