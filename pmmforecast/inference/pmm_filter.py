"""Bayesian filter for a 1D Pairwise Markov Model.

Three usage paths share the same recursion:

* :meth:`PMMFilter1D.var_filter_generator` — pure deterministic, only needs
  ``filter_params``. Yields ``(Var[X_n|Y_1^n], S_n)`` step by step.
  Construct with ``simul_params=None`` if this is the only thing you need.
* :meth:`PMMFilter1D.filter_observations` — feeds an externally-supplied
  ``Y`` trajectory to the filter and returns ``(e_filter, var_filter, S)``
  arrays. Useful for filtering real data (Tutorial 05). ``NaN`` entries are
  treated as missing observations.
* :meth:`PMMFilter1D.filter_state` / :meth:`PMMFilter1D.forecast` — the same
  filter exposing the full state ``Z_n = (X_n, Y_n)`` (needed once ``Y`` has
  gaps) and the multi-step forecast from the end of the series.
* :meth:`PMMFilter1D.filter_generator` — drives the filter from the
  internal simulator (``simul_params`` required); yields ``(x_n, y_n,
  e_filter, var_filter, S_n)`` step by step.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.models.pmm_simulator import PMMSimulator1D
from pmmforecast.utils.exceptions import NumericError
from pmmforecast.utils.log import get_logger

_LOGGER = get_logger(__name__)

# After this many samples we expect the filter MSE to be monotone non-increasing
# (it can still oscillate within a tiny tolerance because of round-off).
_MSE_MONOTONICITY_WARMUP = 5
_MSE_MONOTONICITY_TOL = 1e-9
# The marginal variance of X_n is 1 by construction; an MSE noticeably above
# 1.0 means the recursion is diverging.
_MSE_MARGINAL_VARIANCE = 1.0
_MSE_OVERSHOOT_TOL = 1e-6


@dataclass(frozen=True)
class FilterState:
    """Filtering output for the state ``Z_n = (X_n, Y_n)``, given the
    observed ``Y`` values (``NaN`` = missing).

    Attributes
    ----------
    pred_mean, pred_cov
        ``E[Z_n | observed Y_1^{n-1}]`` (shape ``(n, 2)``) and
        ``Var[Z_n | observed Y_1^{n-1}]`` (shape ``(n, 2, 2)``). Row ``n``
        of ``pred_mean[:, 1]`` is the one-step-ahead forecast of ``Y_n``.
    mean, cov
        ``E[Z_n | observed Y_1^n]`` and ``Var[Z_n | observed Y_1^n]``. At an
        observed step ``mean[n] = (E[X_n | .], y_n)`` and only
        ``cov[n, 0, 0]`` is non-zero ; at a missing step they equal the
        prediction.
    observed
        Boolean mask, ``False`` where ``Y`` is missing.
    nll
        Negative log-likelihood of the observed values,
        ``-log p(y_obs)`` (prediction-error decomposition ; missing steps
        contribute nothing).
    """

    pred_mean: np.ndarray
    pred_cov: np.ndarray
    mean: np.ndarray
    cov: np.ndarray
    observed: np.ndarray
    nll: float


def _kalman_pass(
    params: ParamPMM,
    y: np.ndarray,
    observed: np.ndarray,
    *,
    record: bool,
) -> tuple[float, float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Kalman recursion on ``Z_n = (X_n, Y_n)`` observing ``Y_n`` exactly.

    An observed step is the usual PMM update (``Y_n`` becomes known, only
    ``X_n`` stays uncertain) ; a missing step keeps the prediction. Written
    with Python scalars : per-step 2x2 numpy arithmetic is ~10x slower.

    Returns ``(nll, min_s_yy, arrays)`` where ``min_s_yy`` is the smallest
    predictive variance of ``Y`` at an observed step and ``arrays`` is
    ``(pred_mean, pred_cov, mean, cov)`` if ``record`` else ``None``.
    Raises :class:`NumericError` on non-finite or degenerate values.
    """
    n = y.size
    a1, a2, a3, a4 = (float(v) for v in params.get_alpha_1234())
    b1, b2, b3 = (float(v) for v in params.get_beta_123())
    mu_0 = params.get_mu_0()
    gamma_0 = params.get_gamma_0()
    y_list = y.tolist()
    observed_list = observed.tolist()
    pred_rows: list[tuple[float, float, float, float, float]] = []
    post_rows: list[tuple[float, float, float, float, float]] = []
    log_2pi = math.log(2.0 * math.pi)
    nll = 0.0
    min_s_yy = math.inf
    m0 = m1 = c00 = c01 = c11 = 0.0
    for k in range(n):
        if k == 0:
            pm0, pm1 = float(mu_0[0]), float(mu_0[1])
            p00, p01, p11 = float(gamma_0[0, 0]), float(gamma_0[0, 1]), float(gamma_0[1, 1])
        else:
            pm0 = a1 * m0 + a2 * m1
            pm1 = a3 * m0 + a4 * m1
            ac00 = a1 * c00 + a2 * c01
            ac01 = a1 * c01 + a2 * c11
            ac10 = a3 * c00 + a4 * c01
            ac11 = a3 * c01 + a4 * c11
            p00 = ac00 * a1 + ac01 * a2 + b1
            p01 = ac00 * a3 + ac01 * a4 + b2
            p11 = ac10 * a3 + ac11 * a4 + b3
        if not (math.isfinite(pm0) and math.isfinite(pm1) and math.isfinite(p00) and math.isfinite(p01)):
            raise NumericError(f"non-finite prediction at filter step {k}")
        if not math.isfinite(p11) or abs(p11) < 1e-300:
            raise NumericError(f"S_n[1,1] degenerate at filter step {k}: {p11!r}")
        if record:
            pred_rows.append((pm0, pm1, p00, p01, p11))
        if observed_list[k]:
            y_k = y_list[k]
            resid = y_k - pm1
            m0 = pm0 + p01 / p11 * resid
            m1 = y_k
            c00 = p00 - p01 * p01 / p11
            c01 = c11 = 0.0
            if not (math.isfinite(m0) and math.isfinite(c00)):
                raise NumericError(f"non-finite E[X_n|Y] / Var[X_n|Y] at filter step {k}")
            min_s_yy = min(min_s_yy, p11)
            if p11 > 0.0:
                nll += 0.5 * (resid * resid / p11 + math.log(p11) + log_2pi)
            else:
                nll = math.inf
        else:
            m0, m1, c00, c01, c11 = pm0, pm1, p00, p01, p11
        if record:
            post_rows.append((m0, m1, c00, c01, c11))
    if not record:
        return nll, min_s_yy, None
    pred, post = np.array(pred_rows).reshape(n, 5), np.array(post_rows).reshape(n, 5)
    return nll, min_s_yy, (pred[:, :2], _sym_2x2(pred[:, 2:]), post[:, :2], _sym_2x2(post[:, 2:]))


def _sym_2x2(entries: np.ndarray) -> np.ndarray:
    """``(n, 3)`` rows ``(s00, s01, s11)`` -> ``(n, 2, 2)`` symmetric matrices."""
    out = np.empty((entries.shape[0], 2, 2))
    out[:, 0, 0] = entries[:, 0]
    out[:, 0, 1] = out[:, 1, 0] = entries[:, 1]
    out[:, 1, 1] = entries[:, 2]
    return out


def _observed_mask(y: np.ndarray) -> np.ndarray:
    """``~isnan(y)`` ; raise on ``±inf`` (corrupt data, not a missing value)."""
    if np.isinf(y).any():
        raise NumericError(f"y contains {int(np.isinf(y).sum())} infinite value(s); use NaN for missing data")
    observed = ~np.isnan(y)
    if not observed.any():
        raise ValueError("y contains no observed (non-NaN) value")
    return observed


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
                "PMMFilter1D was constructed with simul_params=None; pass a ParamPMM to enable internal simulation."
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
                raise NumericError(f"non-finite S_n at filter step {n}: {s_n.tolist()}")
            denom = s_n[1, 1]
            if not np.isfinite(denom) or abs(denom) < 1e-300:
                raise NumericError(f"S_n[1,1] degenerate at filter step {n}: {denom!r}")
            var_filter = s_n[0, 0] - s_n[0, 1] ** 2 / denom
            if not np.isfinite(var_filter):
                raise NumericError(f"non-finite Var[X_n|Y_1^n] at filter step {n}: {var_filter!r}")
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
                f"non-finite E[X_n|Y_1^n] at step {n}: {e_filter!r} (y_n={y_n}, m={m.tolist()}, S_n={s_n.tolist()})"
            )
        return float(e_filter)

    def filter_observations(
        self,
        y_array: Iterable[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter an externally-supplied ``Y`` trajectory.

        Parameters
        ----------
        y_array
            Iterable of length :attr:`n_samples` carrying the observations.
            Accepts a 1-D :class:`numpy.ndarray`, a list, or any iterable.
            ``NaN`` marks a missing observation : the filter then predicts
            without updating (see :meth:`filter_state`).

        Returns
        -------
        e_filter, var_filter, s_array
            All of length :attr:`n_samples`. ``e_filter[k] = E[X_k | Y_1^k]``,
            ``var_filter[k] = Var[X_k | Y_1^k]`` (conditioning on the observed
            values only), ``s_array[k]`` is the joint predictive covariance
            ``S_k = Var[(X_k, Y_k) | Y_1^{k-1}]``. When ``Y`` has gaps, use
            :meth:`filter_state` to also get the prediction of the missing
            ``Y`` values.

        Raises
        ------
        ValueError
            If ``y_array`` does not contain exactly ``n_samples`` elements,
            or contains no observed value.
        NumericError
            If ``y_array`` contains ``±inf`` or any step produces a
            non-finite / degenerate value.

        Notes
        -----
        Does not require an internal simulator: a
        ``PMMFilter1D(None, params, n).filter_observations(y)`` call works
        as long as ``len(y) == n``.
        """
        state = self.filter_state(y_array)
        return state.mean[:, 0].copy(), state.cov[:, 0, 0].copy(), state.pred_cov

    def filter_state(self, y_array: Iterable[float]) -> FilterState:
        """Filter ``Y`` (``NaN`` = missing) and return the full state of ``Z = (X, Y)``.

        At an observed step this is the usual PMM filter. At a missing step
        ``Y_n`` is unknown too, so the filter only predicts :
        ``E[Z_n | .] = A E[Z_{n-1} | .]`` and
        ``Var[Z_n | .] = A Var[Z_{n-1} | .] A^T + B B^T``. The predicted
        value of a missing ``Y_n`` is ``mean[n, 1]``.

        Raises the same exceptions as :meth:`filter_observations`.
        """
        y_arr = np.asarray(list(y_array), dtype=float)
        if y_arr.shape != (self.n_samples,):
            raise ValueError(f"y_array must be 1-D of length {self.n_samples}, got shape {y_arr.shape}")
        observed = _observed_mask(y_arr)
        nll, _, arrays = _kalman_pass(self.filter_params, y_arr, observed, record=True)
        assert arrays is not None
        pred_mean, pred_cov, mean, cov = arrays
        return FilterState(pred_mean, pred_cov, mean, cov, observed, nll)

    def forecast(self, y_array: Iterable[float], horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Forecast ``Z_{N+1}, ..., Z_{N+horizon}`` given the observed ``Y_1^N``.

        ``y_array`` has length :attr:`n_samples` (``= N``) and may contain
        ``NaN`` (missing values, including at the end). Returns
        ``(mean, cov)`` of shapes ``(horizon, 2)`` and ``(horizon, 2, 2)`` ;
        ``mean[k - 1, 1]`` is the k-step forecast of ``Y`` and
        ``cov[k - 1, 1, 1]`` its variance.
        """
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {horizon}")
        y_arr = np.asarray(list(y_array), dtype=float)
        if y_arr.shape != (self.n_samples,):
            raise ValueError(f"y_array must be 1-D of length {self.n_samples}, got shape {y_arr.shape}")
        padded = np.concatenate([y_arr, np.full(horizon, np.nan)])
        observed = _observed_mask(padded)
        _, _, arrays = _kalman_pass(self.filter_params, padded, observed, record=True)
        assert arrays is not None
        _, _, mean, cov = arrays
        return mean[self.n_samples :], cov[self.n_samples :]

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
                n,
                float(y_new),
                e_filter,
                y_n,
                s_n,
                a_row_xy,
                a_row_uv,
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
                    "filter Var[X_n|Y_1^n] increased between n=%d and n=%d (jump=%.3e)",
                    _MSE_MONOTONICITY_WARMUP + bad,
                    _MSE_MONOTONICITY_WARMUP + bad + 1,
                    float(diffs[bad]),
                )
            if np.any(tail > _MSE_MARGINAL_VARIANCE + _MSE_OVERSHOOT_TOL):
                bad_idx = int(np.argmax(tail > _MSE_MARGINAL_VARIANCE + _MSE_OVERSHOOT_TOL))
                _LOGGER.warning(
                    "filter Var[X_n|Y_1^n] = %.4e exceeds marginal variance 1.0 at n=%d — model is diverging.",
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
