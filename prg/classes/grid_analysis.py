"""Read and analyse grid-scan results saved by the theoretical-error sweep.

The natural source is the LZMA-compressed pickle produced by
:mod:`prg.run_theoretical_error` (when invoked with ``--grid-samples > 0``)
— use :meth:`GridAnalysis.from_lzma` to load it.

For interactive use (notebooks, ad-hoc scans built from
:func:`~prg.classes.pmm_theoretical.run_one_experiment`) the constructor
also accepts a plain in-memory ``results`` dict.

.. warning::

    :meth:`GridAnalysis.from_lzma` deserialises a pickle. Pickle files
    can execute arbitrary code on load — **only open files you produced
    yourself** or that you obtained from a trusted source. The method
    issues a :class:`UserWarning` at every call to make that visible.
"""

from __future__ import annotations

import lzma
import pickle
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from prg.utils.parser import EPS

_T = TypeVar("_T")

# Single source of truth for the pickle-load warning text — re-used by
# ParamPMMGenerator so the security message stays consistent.
_PICKLE_WARNING = (
    "loading pickle data from {path!s}: pickle can execute arbitrary "
    "code; only open files you produced yourself or trust. Set "
    "PYTHONWARNINGS=ignore::UserWarning to silence."
)


class GridAnalysis:
    """Inspect a grid scan of theoretical PMM/HMM results.

    Parameters
    ----------
    results
        Mapping ``exp_id -> result_dict`` as produced by
        :func:`~prg.classes.pmm_theoretical.run_one_experiment`. Use
        :meth:`from_lzma` to load such a mapping from disk.
    """

    def __init__(self, results: dict[Any, dict[str, Any]]) -> None:
        self._results = results

    @classmethod
    def from_lzma(
        cls,
        root: str | Path,
        grid_samples: int,
        n_samples: int,
        start_predict_index: int,
    ) -> GridAnalysis:
        """Load a grid scan from
        ``<root>/lzma/listResultsTh_<grid>_<n>_<start>.lzma``.

        .. warning::

            Reads a pickle file. **Only call this on files you produced
            yourself or fully trust** — pickle can execute arbitrary
            Python on load. The method emits a :class:`UserWarning`
            stating the path so the call is auditable.
        """
        lzma_dir = (Path(root) / "lzma").resolve()
        filename = (
            lzma_dir
            / f"listResultsTh_{grid_samples}_{n_samples}_{start_predict_index}.lzma"
        )
        warnings.warn(
            _PICKLE_WARNING.format(path=filename),
            UserWarning,
            stacklevel=2,
        )
        with lzma.open(filename, "rb") as handle:
            results: dict[Any, dict[str, Any]] = pickle.load(handle)
        return cls(results)

    # ------------------------------------------------------------------ basic accessors

    def __len__(self) -> int:
        return len(self._results)

    def get_pmm_models(
        self, keys: Sequence[tuple[int, _T]],
    ) -> list[tuple[float, float, float, float, float]]:
        """Return the (a, b, c, d, e) tuples of the listed cohort entries."""
        return [self._results[exp_id]["tuple_param_pmm"] for exp_id, _ in keys]

    def get_parameter(
        self, keys: Sequence[tuple[int, _T]], param: str,
    ) -> list[Any]:
        """Look up ``param`` in each listed result.

        Returns ``list[Any]`` because the result-dict's value type depends
        on the key (numpy arrays for matrices, floats for determinants,
        bool for sigma-equality flags, …); callers cast to the concrete
        type they expect.
        """
        return [self._results[exp_id][param] for exp_id, _ in keys]

    # ------------------------------------------------------------------ filters

    def models_with_det_bbt_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_bbt_pmm"]) for k, v in self._results.items()
            if v["det_bbt_pmm"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_det_gamma_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_gamma_pmm"]) for k, v in self._results.items()
            if v["det_gamma_pmm"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_det_a_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_a_pmm"]) for k, v in self._results.items()
            if v["det_a_pmm"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_det_lambda_zero(self) -> list[tuple[int, float]]:
        out = [
            (k, v["det_lambda_pmm"]) for k, v in self._results.items()
            if v["det_lambda_pmm"] < 10 * EPS
        ]
        return sorted(out, key=lambda x: x[1])

    def models_with_l1_or_l2_zero(self, tol: float = 1e-7) -> list[tuple[int, Any]]:
        """Return ``(exp_id, FilterLimitQuadratic)`` for models where one of the
        quadratic roots is approximately zero.

        ``filter_limit_pmm`` was a 6-tuple before v0.7.0; it is now a
        :class:`~prg.classes.pmm_theoretical.FilterLimitQuadratic` dataclass
        and the access pattern is ``limit.l1, limit.l2``. The legacy 6-tuple
        layout is still recognised for older lzma artefacts.
        """
        out: list[tuple[int, Any]] = []
        for k, v in self._results.items():
            limit = v["filter_limit_pmm"]
            l_1 = limit.l1 if hasattr(limit, "l1") else limit[4]
            l_2 = limit.l2 if hasattr(limit, "l2") else limit[5]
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
