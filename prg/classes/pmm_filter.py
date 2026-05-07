"""Bayesian filter for a 1D Pairwise Markov Model."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_simulator import PMMSimulator1D
from prg.utils.exceptions import NumericError
from prg.utils.log import get_logger

_LOGGER = get_logger(__name__)

# After this many samples we expect the filter MSE to be monotone non-increasing
# (it can still oscillate within a tiny tolerance because of round-off).
_MSE_MONOTONICITY_WARMUP = 5
_MSE_MONOTONICITY_TOL = 1e-9
# The marginal variance of X_n is 1 by construction; an MSE noticeably above
# 1.0 means the recursion is diverging.
_MSE_MARGINAL_VARIANCE = 1.0
_MSE_OVERSHOOT_TOL = 1e-6


class PMMFilter1D:
    """Online Bayesian filter for a 1D PMM with zero mean and unit variance.

    The filter operates on data simulated by an internal :class:`PMMSimulator1D`
    that owns the random source. Pass ``simul_params=None`` when only the
    deterministic variance recursion (:meth:`var_filter_generator`) is needed.
    """

    def __init__(
        self,
        simul_params: ParamPMM | None,
        filter_params: ParamPMM,
        n_samples: int,
    ) -> None:
        self.filter_params = filter_params
        self.simul_params = simul_params
        self.n_samples = n_samples
        self._simulator = PMMSimulator1D(simul_params, n_samples) if simul_params is not None else None

    # ------------------------------------------------------------------ seeding

    def _require_simulator(self) -> PMMSimulator1D:
        """Return the simulator, raising if it was not provided.

        ``simul_params=None`` is only valid when the deterministic
        :meth:`var_filter_generator` is the only thing the caller intends to
        run. Any stochastic path goes through this helper so we get a clear
        error rather than an obscure ``AttributeError``.
        """
        if self._simulator is None:
            raise RuntimeError(
                "PMMFilter1D was constructed with simul_params=None; pass a "
                "ParamPMM to enable simulation/filtering."
            )
        return self._simulator

    def generate_new_seed(self) -> int:
        return self._require_simulator().generate_new_seed()

    def set_seed(self, seed: int) -> None:
        self._require_simulator().set_seed(seed)

    # ------------------------------------------------------------------ recursions

    def var_filter_generator(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield ``(Var[X_n | Y_1^n], S_n)`` for n = 0, ..., n_samples-1.

        Raises :class:`NumericError` if the recursion produces a NaN/Inf.
        """
        alpha_1 = self.filter_params.get_alpha_1()
        alpha_3 = self.filter_params.get_alpha_3()
        a13_outer = np.array(
            [
                [alpha_1 * alpha_1, alpha_1 * alpha_3],
                [alpha_1 * alpha_3, alpha_3 * alpha_3],
            ]
        )
        bbt = self.filter_params.get_bbt()
        var_filter = np.nan
        for n in range(0, self.n_samples):
            if n == 0:
                s_n = self.filter_params.get_gamma_0()
            else:
                s_n = var_filter * a13_outer + bbt
            if not np.all(np.isfinite(s_n)):
                raise NumericError(
                    f"non-finite S_n at filter step {n}: {s_n.tolist()}"
                )
            denom = s_n[1, 1]
            if not np.isfinite(denom) or abs(denom) < 1e-300:
                raise NumericError(
                    f"S_n[1,1] degenerate at filter step {n}: {denom!r}"
                )
            var_filter = s_n[0, 0] - s_n[0, 1] ** 2 / denom
            if not np.isfinite(var_filter):
                raise NumericError(
                    f"non-finite Var[X_n|Y_1^n] at filter step {n}: {var_filter!r}"
                )
            yield var_filter, s_n

    def filter_generator(self) -> Iterator[tuple[float, float, float, float, np.ndarray]]:
        """Yield ``(x_n, y_n, E[X_n | Y_1^n], Var[X_n | Y_1^n], S_n)`` per step.

        Raises :class:`NumericError` if any step produces a NaN/Inf.
        """
        a_row_xy = self.filter_params.get_a_row_xy()
        a_row_uv = self.filter_params.get_a_row_uv()

        sim_gen = self._require_simulator().simulate_generator()
        var_gen = self.var_filter_generator()

        e_filter = np.nan
        y_n = np.nan
        for n in range(0, self.n_samples):
            if n == 0:
                m = self.filter_params.get_mu_0()
            else:
                m = a_row_xy * e_filter + a_row_uv * y_n
            x_n, y_n = next(sim_gen)
            var_filter, s_n = next(var_gen)
            denom = s_n[1, 1]
            e_filter = s_n[0, 1] / denom * (y_n - m[1]) + m[0]
            if not np.isfinite(e_filter):
                raise NumericError(
                    f"non-finite E[X_n|Y_1^n] at step {n}: {e_filter!r} "
                    f"(y_n={y_n}, m={m.tolist()}, S_n={s_n.tolist()})"
                )
            yield x_n, y_n, e_filter, var_filter, s_n

    def run(self) -> np.ndarray:
        """Run one full pass and return the per-step filtering MSE.

        After the warm-up region (``n >= _MSE_MONOTONICITY_WARMUP``) the
        deterministic filter variance is checked for monotonicity and is
        compared to the marginal variance ``1.0``; either violation logs a
        WARNING.
        """
        gen = self.filter_generator()
        tab = np.array([list(t[0:4]) for t in gen])
        var_filter = tab[:, 3]
        # Monotonicity check on the deterministic variance recursion.
        if len(var_filter) > _MSE_MONOTONICITY_WARMUP:
            tail = var_filter[_MSE_MONOTONICITY_WARMUP:]
            diffs = np.diff(tail)
            if np.any(diffs > _MSE_MONOTONICITY_TOL):
                bad = int(np.argmax(diffs > _MSE_MONOTONICITY_TOL))
                _LOGGER.warning(
                    "filter Var[X_n|Y_1^n] increased between n=%d and n=%d "
                    "(jump=%.3e)",
                    _MSE_MONOTONICITY_WARMUP + bad,
                    _MSE_MONOTONICITY_WARMUP + bad + 1,
                    float(diffs[bad]),
                )
            if np.any(tail > _MSE_MARGINAL_VARIANCE + _MSE_OVERSHOOT_TOL):
                bad_idx = int(np.argmax(tail > _MSE_MARGINAL_VARIANCE + _MSE_OVERSHOOT_TOL))
                _LOGGER.warning(
                    "filter Var[X_n|Y_1^n] = %.4e exceeds marginal variance 1.0 "
                    "at n=%d — model is diverging.",
                    float(tail[bad_idx]),
                    _MSE_MONOTONICITY_WARMUP + bad_idx,
                )
        return np.square(tab[:, 2] - tab[:, 0])


def run_one_experiment(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter the same simulated trajectory with PMM and HMM parameters.

    Logs the seed used by the experiment at ``DEBUG`` level (so a CLI run
    with ``--verbose 2`` records the exact reproducibility data).
    """
    hmm_filter = PMMFilter1D(pmm_params, hmm_params, n_samples)
    seed = hmm_filter.generate_new_seed()
    _LOGGER.debug("filter experiment: seed=%d, n_samples=%d", seed, n_samples)
    hmm_mse_instant = hmm_filter.run()

    pmm_filter = PMMFilter1D(pmm_params, pmm_params, n_samples)
    pmm_filter.set_seed(seed)
    pmm_mse_instant = pmm_filter.run()

    return pmm_mse_instant, hmm_mse_instant
