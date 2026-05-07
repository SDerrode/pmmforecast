"""Bayesian filter for a 1D Pairwise Markov Model.

Three usage paths share the same recursion:

* :meth:`PMMFilter1D.var_filter_generator` — pure deterministic, only needs
  ``filter_params``. Yields ``(Var[X_n|Y_1^n], S_n)`` step by step.
  Construct with ``simul_params=None`` if this is the only thing you need.
* :meth:`PMMFilter1D.filter_observations` — feeds an externally-supplied
  ``Y`` trajectory to the filter and returns ``(e_filter, var_filter, S)``
  arrays. Useful for filtering real data (Tutorial 05).
* :meth:`PMMFilter1D.filter_generator` — drives the filter from the
  internal simulator (``simul_params`` required); yields ``(x_n, y_n,
  e_filter, var_filter, S_n)`` step by step.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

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

    Parameters
    ----------
    simul_params
        Model used to simulate the trajectory. Pass ``None`` if you only
        intend to use :meth:`var_filter_generator` or
        :meth:`filter_observations` on externally-supplied ``Y``.
    filter_params
        Model used by the filter (typically equal to ``simul_params`` for
        a *matched* filter, or the constrained HMM analogue for the
        mismatched comparison).
    n_samples
        Length of the trajectory.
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
        :meth:`var_filter_generator` or :meth:`filter_observations` is the
        only thing the caller intends to run. Any path that draws random
        samples internally goes through this helper so we get a clear
        error rather than an obscure ``AttributeError``.
        """
        if self._simulator is None:
            raise RuntimeError(
                "PMMFilter1D was constructed with simul_params=None; pass a "
                "ParamPMM to enable internal simulation."
            )
        return self._simulator

    def generate_new_seed(self) -> int:
        return self._require_simulator().generate_new_seed()

    def set_seed(self, seed: int) -> None:
        self._require_simulator().set_seed(seed)

    # ------------------------------------------------------------------ recursions

    def var_filter_generator(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield ``(Var[X_n | Y_1^n], S_n)`` for n = 0, ..., n_samples-1.

        Pure deterministic — no observations are consumed, only the
        model's ``A`` and ``BBt`` drive the recursion. Raises
        :class:`NumericError` if any step produces a NaN/Inf.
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

    def _apply_observation(
        self,
        n: int,
        y_n: float,
        e_prev: float,
        y_prev: float,
        s_n: np.ndarray,
        a_row_xy: np.ndarray,
        a_row_uv: np.ndarray,
    ) -> float:
        """Apply one observation update: predict the conditional mean and
        condition on ``y_n`` to produce ``e_filter = E[X_n | Y_1^n]``.

        Shared between :meth:`filter_generator` and
        :meth:`filter_observations`. Pure function of its inputs except
        for ``self.filter_params`` (the model). Raises :class:`NumericError`
        if the result is non-finite.
        """
        if n == 0:
            m = self.filter_params.get_mu_0()
        else:
            m = a_row_xy * e_prev + a_row_uv * y_prev
        denom = s_n[1, 1]
        e_filter = s_n[0, 1] / denom * (y_n - m[1]) + m[0]
        if not np.isfinite(e_filter):
            raise NumericError(
                f"non-finite E[X_n|Y_1^n] at step {n}: {e_filter!r} "
                f"(y_n={y_n}, m={m.tolist()}, S_n={s_n.tolist()})"
            )
        return float(e_filter)

    def filter_observations(
        self, y_array: Iterable[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter an externally-supplied ``Y`` trajectory.

        Parameters
        ----------
        y_array
            Iterable of length :attr:`n_samples` carrying the observations.
            Accepts a 1-D :class:`numpy.ndarray`, a list, or any iterable.

        Returns
        -------
        e_filter, var_filter, s_array
            All of length :attr:`n_samples`. ``e_filter[k] = E[X_k | Y_1^k]``,
            ``var_filter[k] = Var[X_k | Y_1^k]``, ``s_array[k]`` is the
            joint covariance ``S_k``.

        Raises
        ------
        ValueError
            If ``y_array`` does not contain exactly ``n_samples`` elements.
        NumericError
            If any step produces a NaN/Inf — see
            :meth:`var_filter_generator` and :meth:`_apply_observation`.

        Notes
        -----
        Does not require an internal simulator: a
        ``PMMFilter1D(None, params, n).filter_observations(y)`` call works
        as long as ``len(y) == n``.
        """
        y_arr = np.asarray(list(y_array), dtype=float)
        if y_arr.shape != (self.n_samples,):
            raise ValueError(
                f"y_array must be 1-D of length {self.n_samples}, got shape {y_arr.shape}"
            )
        a_row_xy = self.filter_params.get_a_row_xy()
        a_row_uv = self.filter_params.get_a_row_uv()
        var_gen = self.var_filter_generator()

        e_filter_arr = np.zeros(self.n_samples)
        var_filter_arr = np.zeros(self.n_samples)
        s_arr = np.zeros((self.n_samples, 2, 2))

        e_prev = np.nan
        y_prev = np.nan
        for k in range(self.n_samples):
            var_filter, s_n = next(var_gen)
            y_n = float(y_arr[k])
            e_filter = self._apply_observation(
                k, y_n, e_prev, y_prev, s_n, a_row_xy, a_row_uv,
            )
            e_filter_arr[k] = e_filter
            var_filter_arr[k] = var_filter
            s_arr[k] = s_n
            e_prev = e_filter
            y_prev = y_n
        return e_filter_arr, var_filter_arr, s_arr

    def filter_generator(self) -> Iterator[tuple[float, float, float, float, np.ndarray]]:
        """Yield ``(x_n, y_n, E[X_n | Y_1^n], Var[X_n | Y_1^n], S_n)`` per step.

        Drives the filter from the internal simulator. Requires
        ``simul_params`` to have been passed at construction. Raises
        :class:`NumericError` if any step produces a NaN/Inf.
        """
        a_row_xy = self.filter_params.get_a_row_xy()
        a_row_uv = self.filter_params.get_a_row_uv()

        sim_gen = self._require_simulator().simulate_generator()
        var_gen = self.var_filter_generator()

        e_filter = np.nan
        y_n = np.nan
        for n in range(0, self.n_samples):
            x_new, y_new = next(sim_gen)
            var_filter, s_n = next(var_gen)
            e_new = self._apply_observation(
                n, float(y_new), e_filter, y_n, s_n, a_row_xy, a_row_uv,
            )
            yield x_new, float(y_new), e_new, var_filter, s_n
            e_filter, y_n = e_new, float(y_new)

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
