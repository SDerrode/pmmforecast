"""Parameter estimation for 1D Pairwise Markov Models.

Two complementary estimators are exposed:

* :func:`estimate_pmm_from_moments` — fast deterministic estimator that
  matches the empirical lag-0/lag-1 covariances of an observed
  ``(X_n, Y_n)`` trajectory to the entries of the theoretical PMM
  covariance matrix Γ_PMM. ``O(n)`` cost, no optimisation.

* :func:`estimate_pmm_mle` — maximum-likelihood estimate via
  ``scipy.optimize.minimize``, initialised by the moments estimator.
  Slower but tighter for long enough trajectories. **Experimental** —
  it assumes both ``X`` and ``Y`` are observable.

* :func:`estimate_pmm_mle_y_only` — same idea, but from observations
  ``Y`` alone (the realistic filtering scenario). Uses the
  prediction-error decomposition / Kalman likelihood. The marginal
  distribution of ``Y`` is invariant under the sign flip
  ``(b, d, e) → -(b, d, e)`` ; we resolve the ambiguity by enforcing
  ``b ≥ 0`` post-optimisation.

Both estimators standardise the input series to mean 0 / variance 1
before matching, since the PMM is defined as zero-mean unit-variance.
The estimated tuple therefore characterises the *standardised* series,
not the raw signal.

The lower-level building blocks (:func:`standardise`,
:func:`empirical_moments`, :func:`neg_log_likelihood_xy`,
:func:`neg_log_likelihood_y_only`) are public so that downstream
modules — :mod:`prg.classes.hypothesis_test`, the property tests,
or third-party code — can compose them without importing private
implementation details.

References
----------
- Sections 1-2 of the LaTeX companion (`docs/PMCParametersAnalysis/`)
  for the definition of Γ_PMM.
- Pieczynski W. (2003), "Pairwise Markov chains", IEEE TPAMI - for the
  general framework PMM ⊃ HMM.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import scipy.optimize as sp_opt

from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_filter import PMMFilter1D
from prg.utils.exceptions import NumericError, ParamPMMError
from prg.utils.log import get_logger

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

_LOGGER = get_logger(__name__)

# Exceptions that legitimately mean "this tuple is invalid, treat its NLL
# as +∞" and should not propagate out of an objective function.
_TUPLE_REJECTED_EXCEPTIONS: tuple[type[Exception], ...] = (
    ParamPMMError,
    NumericError,
    np.linalg.LinAlgError,
    ValueError,
)


__all__ = [
    "empirical_moments",
    "estimate_pmm_from_moments",
    "estimate_pmm_mle",
    "estimate_pmm_mle_y_only",
    "neg_log_likelihood_xy",
    "neg_log_likelihood_y_only",
    "standardise",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def standardise(arr: ArrayLike) -> np.ndarray:
    """Centre and rescale ``arr`` to mean 0 / variance 1 (population stddev).

    Raises
    ------
    ValueError
        If the input has near-zero variance (``std < 1e-12``) — the
        series is constant up to numerical noise and PMM estimation
        would be ill-defined.
    """
    a = np.asarray(arr, dtype=float)
    centred = a - a.mean()
    std = centred.std(ddof=0)
    if std < 1e-12:
        msg = (
            f"input series has near-zero variance (std={std:.3e}); "
            "PMM estimation requires non-degenerate data."
        )
        raise ValueError(msg)
    return centred / std


def empirical_moments(
    x: ArrayLike,
    y: ArrayLike,
) -> tuple[float, float, float, float, float]:
    """Return ``(a, b, c, d, e)`` from the empirical lag-0/lag-1 covariances.

    The mapping follows directly from Γ_PMM (`prg.classes.param_pmm`):
    ``a = E[X_n X_{n+1}]``, ``b = E[X_n Y_n]``, ``c = E[Y_n Y_{n+1}]``,
    ``d = E[X_n Y_{n+1}]``, ``e = E[Y_n X_{n+1}]``.

    The series are auto-standardised to unit variance before matching,
    so the PMM assumption ``Var[X_n] = Var[Y_n] = 1`` holds by
    construction.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape:
        msg = f"x and y must have the same shape, got {x_arr.shape} and {y_arr.shape}"
        raise ValueError(msg)
    if x_arr.ndim != 1:
        msg = f"x must be 1-D, got shape {x_arr.shape}"
        raise ValueError(msg)
    if x_arr.size < 2:
        msg = f"need at least 2 samples, got {x_arr.size}"
        raise ValueError(msg)

    x_arr = standardise(x_arr)
    y_arr = standardise(y_arr)

    b_hat = float(np.mean(x_arr * y_arr))
    a_hat = float(np.mean(x_arr[:-1] * x_arr[1:]))
    c_hat = float(np.mean(y_arr[:-1] * y_arr[1:]))
    d_hat = float(np.mean(x_arr[:-1] * y_arr[1:]))
    e_hat = float(np.mean(y_arr[:-1] * x_arr[1:]))
    return a_hat, b_hat, c_hat, d_hat, e_hat


# ---------------------------------------------------------------------------
# Optimiser plumbing
# ---------------------------------------------------------------------------


def _run_mle_optimiser(
    nll_fn: Callable[..., float],
    x0_arr: np.ndarray,
    args: tuple,
    *,
    method: str,
    max_iter: int,
    label: str,
) -> sp_opt.OptimizeResult:
    """Wrap ``scipy.optimize.minimize`` with a uniform convergence-warning
    contract. Used by every MLE in this module so the log message format
    stays consistent and the ``options`` plumbing is centralised.
    """
    result = sp_opt.minimize(
        nll_fn,
        x0=x0_arr,
        args=args,
        method=method,
        options={"maxiter": max_iter},
    )
    if not result.success:
        _LOGGER.warning("%s did not converge: %s", label, result.message)
    return result


# ---------------------------------------------------------------------------
# Moments estimator
# ---------------------------------------------------------------------------


def estimate_pmm_from_moments(
    x: ArrayLike,
    y: ArrayLike,
) -> ParamPMM:
    """Estimate the (a, b, c, d, e) tuple from sample lag-1 covariances.

    Matches the empirical 4×4 covariance of ``(X_n, Y_n, X_{n+1}, Y_{n+1})``
    to Γ_PMM ; rescales the inputs to unit variance to enforce the PMM
    stationarity assumption. ``O(n)`` cost, no optimisation, deterministic.

    Parameters
    ----------
    x, y
        Two 1-D arrays of equal length carrying the observed state and
        observation trajectories.

    Returns
    -------
    :class:`ParamPMM`
        Reconstructed PMM. May not coincide with any "ground-truth" PMM
        if the data is not actually generated by a PMM (see Tutorial 05);
        in that case the recovered tuple is the closest PMM in the L²
        sense of the lag-1 cross-covariances.

    Raises
    ------
    :class:`~prg.utils.exceptions.ParamPMMError`
        If the estimated tuple yields a non-positive-definite Γ — happens
        when the empirical moments are inconsistent with any stationary
        PMM (e.g. very short or pathological series).
    """
    a_hat, b_hat, c_hat, d_hat, e_hat = empirical_moments(x, y)
    try:
        return ParamPMM(a_hat, b_hat, c_hat, d_hat, e_hat)
    except ParamPMMError as exc:
        msg = (
            f"estimated tuple (a={a_hat:+.3f}, b={b_hat:+.3f}, "
            f"c={c_hat:+.3f}, d={d_hat:+.3f}, e={e_hat:+.3f}) yields a "
            f"non-PD covariance: {exc}"
        )
        raise ParamPMMError(msg) from exc


# ---------------------------------------------------------------------------
# Joint (X, Y) maximum-likelihood estimator
# ---------------------------------------------------------------------------


def neg_log_likelihood_xy(
    params_tuple: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> float:
    """Negative log-likelihood of an observed trajectory under PMM(params).

    Returns ``+inf`` for tuples that fail the strict PMM constructor
    (non-PD Γ or non-PD BBᵀ), so the optimiser is naturally repelled from
    the algebraic boundary. Internally the joint Gaussian density is
    factored as ``p(z_1) · ∏ p(z_n | z_{n-1})`` since this is exactly the
    form the PMM dynamics provide (eqs. (2)-(4) of the LaTeX intro).
    """
    try:
        params = ParamPMM(*params_tuple)
    except ParamPMMError:
        return np.inf

    a_matrix = params.get_a_matrix()
    bbt = params.get_bbt()
    q1 = params.get_q1()
    n = x_arr.shape[0]

    try:
        q1_inv = np.linalg.inv(q1)
        bbt_inv = np.linalg.inv(bbt)
        sign_q1, log_det_q1 = np.linalg.slogdet(q1)
        sign_bbt, log_det_bbt = np.linalg.slogdet(bbt)
        if sign_q1 <= 0 or sign_bbt <= 0:
            return np.inf
    except np.linalg.LinAlgError:
        return np.inf

    z = np.column_stack([x_arr, y_arr])

    # Initial term — z_1 ~ N(0, Q_1).
    z1 = z[0]
    nll = 0.5 * float(z1 @ q1_inv @ z1) + 0.5 * log_det_q1

    # Innovations — for n ≥ 2, z_n - A z_{n-1} ~ N(0, BBᵀ).
    innovations = z[1:] - z[:-1] @ a_matrix.T  # (n-1, 2)
    quad = float(np.sum(innovations @ bbt_inv * innovations))
    nll += 0.5 * quad + 0.5 * (n - 1) * log_det_bbt

    # 2-D Gaussian normaliser, summed over n joint observations.
    nll += n * np.log(2.0 * np.pi)
    return nll


def estimate_pmm_mle(
    x: ArrayLike,
    y: ArrayLike,
    *,
    x0: tuple[float, float, float, float, float] | None = None,
    method: str = "Nelder-Mead",
    max_iter: int = 2000,
) -> tuple[ParamPMM, sp_opt.OptimizeResult]:
    """Estimate (a, b, c, d, e) by maximum likelihood. **Experimental.**

    Optimises ``-log L(a, b, c, d, e | X, Y)`` via ``scipy.optimize.minimize``
    starting from the moments estimate (or from ``x0`` if supplied). Series
    are auto-standardised to unit variance.

    Parameters
    ----------
    x, y
        Observed state and observation trajectories.
    x0
        Optional initial guess. Defaults to the moments estimator.
    method
        Any ``scipy.optimize.minimize`` method. ``"Nelder-Mead"`` (default)
        is robust to the +∞ wall at the PMM boundary; ``"L-BFGS-B"`` is
        faster but assumes finite gradients everywhere.
    max_iter
        Forwarded as ``options={"maxiter": max_iter}``.

    Returns
    -------
    params, result
        The MLE :class:`ParamPMM` and the underlying ``OptimizeResult`` so
        callers can inspect convergence diagnostics. A ``WARNING`` is
        logged if the optimiser does not converge.

    Notes
    -----
    Assumes *both* X and Y are observed. The "Y only" case is covered by
    :func:`estimate_pmm_mle_y_only`.
    """
    x_arr = standardise(np.asarray(x, dtype=float))
    y_arr = standardise(np.asarray(y, dtype=float))
    if x_arr.shape != y_arr.shape:
        msg = "x and y must have the same length"
        raise ValueError(msg)
    if x_arr.size < 5:
        msg = f"need at least 5 samples for MLE, got {x_arr.size}"
        raise ValueError(msg)

    x0_arr = (
        np.asarray(x0, dtype=float)
        if x0 is not None
        else np.asarray(empirical_moments(x_arr, y_arr), dtype=float)
    )

    result = _run_mle_optimiser(
        neg_log_likelihood_xy,
        x0_arr,
        (x_arr, y_arr),
        method=method,
        max_iter=max_iter,
        label="MLE",
    )

    a, b, c, d, e = result.x
    try:
        params = ParamPMM(a, b, c, d, e)
    except ParamPMMError as exc:
        msg = f"MLE returned an invalid tuple {tuple(result.x)}: {exc}"
        raise ParamPMMError(msg) from exc
    return params, result


# ---------------------------------------------------------------------------
# Y-only MLE (Kalman likelihood)
# ---------------------------------------------------------------------------


def neg_log_likelihood_y_only(
    params_tuple: np.ndarray,
    y_arr: np.ndarray,
) -> float:
    r"""Negative log-likelihood of ``Y_1^N`` alone under the PMM.

    Uses the **prediction-error decomposition** (a.k.a. "Kalman
    likelihood"):

    .. math::
        \log p(y_1^N|\theta) = \sum_{n=1}^N \log p(y_n | y_1^{n-1}, \theta).

    The conditional ``p(Y_n | Y_1^{n-1}, theta)`` is Gaussian with mean
    ``m_n^Y = alpha_3 * E[X_{n-1}|Y_1^{n-1}] + alpha_4 * Y_{n-1}`` and
    variance ``S_n^{YY} = alpha_3^2 * Var[X_{n-1}|Y_1^{n-1}] + beta_3``,
    both already computed by :class:`PMMFilter1D`. ``Y_1`` itself has
    marginal ``N(0, 1)`` since the PMM is zero-mean unit-variance.

    Returns ``+inf`` for tuples that fail the strict constructor or
    drive the filter to non-finite values, so the optimiser is repelled
    from the algebraic boundary.
    """
    try:
        params = ParamPMM(*params_tuple)
    except ParamPMMError:
        return np.inf

    n = y_arr.size
    flt = PMMFilter1D(simul_params=None, filter_params=params, n_samples=n)
    try:
        e_filter, _, s_arr = flt.filter_observations(y_arr)
    except _TUPLE_REJECTED_EXCEPTIONS:
        return np.inf

    alpha_3 = params.get_alpha_3()
    alpha_4 = params.get_alpha_4()

    # First sample: Y_1 ~ N(0, 1).
    nll = 0.5 * (float(y_arr[0]) ** 2 + np.log(2.0 * np.pi))

    # Subsequent samples: prediction-error contributions.
    for k in range(1, n):
        m_y = alpha_3 * e_filter[k - 1] + alpha_4 * y_arr[k - 1]
        s_yy = float(s_arr[k][1, 1])
        if s_yy <= 1e-15 or not np.isfinite(s_yy):
            return np.inf
        residual = float(y_arr[k] - m_y)
        nll += 0.5 * (residual * residual / s_yy + np.log(2.0 * np.pi * s_yy))
    return float(nll)


def estimate_pmm_mle_y_only(
    y: ArrayLike,
    *,
    x0: tuple[float, float, float, float, float] | None = None,
    method: str = "Nelder-Mead",
    max_iter: int = 2000,
) -> tuple[ParamPMM, sp_opt.OptimizeResult]:
    """Estimate ``(a, b, c, d, e)`` from observations ``Y`` alone.

    Optimises the marginal log-likelihood ``log p(Y_1^N | theta)`` via
    the **innovations / Kalman-likelihood** decomposition — equivalent
    to EM in the limit, but more direct since the PMM filter already
    yields the prediction means and variances. **Experimental.**

    Parameters
    ----------
    y
        1-D observation series. Auto-standardised to mean 0 / variance 1.
    x0
        Optional initial guess. Defaults to a neutral well-conditioned
        PMM tuple (Tutorial 07's ``moderate_pmm``).
    method, max_iter
        Forwarded to :func:`scipy.optimize.minimize`.

    Returns
    -------
    params, result
        MLE :class:`ParamPMM` and the underlying ``OptimizeResult``.

    Notes
    -----
    Identifiability: the PMM is generally identifiable from ``Y`` alone
    only up to a sign convention on ``(b, d, e)`` (the joint marginal
    distribution of ``Y`` is invariant under ``(b, d, e) -> -(b, d, e)``
    when ``X`` is not observed). We post-process the result to enforce
    ``b >= 0``.
    """
    y_raw = np.asarray(y, dtype=float)
    if y_raw.ndim != 1:
        msg = f"y must be 1-D, got shape {y_raw.shape}"
        raise ValueError(msg)
    if y_raw.size < 5:
        msg = f"need at least 5 samples for Y-only MLE, got {y_raw.size}"
        raise ValueError(msg)
    y_arr = standardise(y_raw)

    x0_arr = np.array([0.5, 0.3, 0.1, 0.4, 0.2]) if x0 is None else np.asarray(x0, dtype=float)

    result = _run_mle_optimiser(
        neg_log_likelihood_y_only,
        x0_arr,
        (y_arr,),
        method=method,
        max_iter=max_iter,
        label="Y-only MLE",
    )

    a, b, c, d, e = result.x
    # Sign convention: b >= 0 (Y-only marginal is invariant under
    # (b, d, e) -> -(b, d, e)).
    if b < 0:
        b, d, e = -b, -d, -e

    try:
        params = ParamPMM(a, b, c, d, e)
    except ParamPMMError as exc:
        msg = f"Y-only MLE returned an invalid tuple {tuple(result.x)}: {exc}"
        raise ParamPMMError(msg) from exc
    return params, result
