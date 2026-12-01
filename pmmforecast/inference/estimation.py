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
  prediction-error decomposition / Kalman likelihood ; ``NaN`` values
  in ``Y`` are treated as missing. The law of ``Y``
  depends on the tuple only through ``(c, tr A, det A)`` (``A = Q₂ Q₁⁻¹``,
  see :func:`estimate_pmm_mle_y_only`), so the tuple is **not identifiable**
  from ``Y`` alone: a 2-dimensional set of tuples shares the same
  likelihood. Only the forecasts of ``Y`` are interpretable. The
  sign flip ``(b, d, e) → -(b, d, e)`` is one member of that set ; we
  merely enforce ``b ≥ 0`` post-optimisation as a cosmetic convention.

Both estimators standardise the input series to mean 0 / variance 1
before matching, since the PMM is defined as zero-mean unit-variance.
The estimated tuple therefore characterises the *standardised* series,
not the raw signal.

The lower-level building blocks (:func:`standardise`,
:func:`empirical_moments`, :func:`neg_log_likelihood_xy`,
:func:`neg_log_likelihood_y_only`) are public so that downstream
modules — :mod:`pmmforecast.inference.hypothesis_test`, the property tests,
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
import scipy.signal as sp_signal

from pmmforecast.inference.pmm_filter import _kalman_pass
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.utils.exceptions import NumericError, ParamPMMError
from pmmforecast.utils.log import get_logger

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
    "aic_bic",
    "compute_standard_errors",
    "confidence_intervals",
    "empirical_moments",
    "estimate_pmm_from_moments",
    "estimate_pmm_mle",
    "estimate_pmm_mle_y_only",
    "neg_log_likelihood_xy",
    "neg_log_likelihood_y_only",
    "standardise",
]


# ---------------------------------------------------------------------------
# Information criteria
# ---------------------------------------------------------------------------


def aic_bic(log_likelihood: float, n_params: int, n_obs: int) -> tuple[float, float]:
    """Akaike and Bayesian Information Criteria from a maximised log-likelihood.

    Both criteria penalise model complexity ; lower is better. They are
    useful to compare *non-nested* fits — e.g. two PMMs estimated from
    different starting points, or PMM vs HMM when Wilks' theorem
    regularity conditions are doubtful.

    Parameters
    ----------
    log_likelihood
        Maximised log-likelihood ``log L(theta_hat | data)``.
    n_params
        Number of free parameters. ``5`` for an unrestricted PMM,
        ``2`` for the HMM-constrained sub-model.
    n_obs
        Number of independent observations (typically the joint-trajectory
        length ``N`` for the X+Y likelihood, or the marginal-Y length for
        the Y-only likelihood).

    Returns
    -------
    aic, bic : tuple[float, float]
        ``AIC = 2 * n_params - 2 * log_likelihood`` ;
        ``BIC = n_params * log(n_obs) - 2 * log_likelihood``.
    """
    if n_obs < 1:
        msg = f"n_obs must be at least 1, got {n_obs}"
        raise ValueError(msg)
    if n_params < 0:
        msg = f"n_params must be non-negative, got {n_params}"
        raise ValueError(msg)
    aic = 2.0 * n_params - 2.0 * log_likelihood
    bic = float(n_params * np.log(n_obs)) - 2.0 * log_likelihood
    return aic, bic


# ---------------------------------------------------------------------------
# Asymptotic standard errors / confidence intervals of MLE parameters
# ---------------------------------------------------------------------------


def _numerical_hessian(
    fn: Callable[..., float],
    x: np.ndarray,
    args: tuple,
    eps: float,
) -> np.ndarray:
    """Symmetric central-difference Hessian of a scalar function.

    For a scalar ``fn(x, *args)`` and ``x`` of shape ``(K,)``, returns
    a ``(K, K)`` matrix of second partial derivatives. Off-diagonal
    entries use the standard 4-point central-difference scheme:

    .. math::
        H_{ij} \\approx \\frac{f(x+h e_i + h e_j) - f(x+h e_i - h e_j)
                              - f(x-h e_i + h e_j) + f(x-h e_i - h e_j)}{4 h^2}.

    Diagonal entries use the 3-point central-difference scheme. The
    matrix is symmetrised at the end to absorb finite-difference noise.
    """
    n = x.size
    h_eye = eps * np.eye(n)
    hessian = np.zeros((n, n))
    f_centre = fn(x, *args)

    for i in range(n):
        # Diagonal: f(x + h e_i) - 2 f(x) + f(x - h e_i)
        f_plus = fn(x + h_eye[i], *args)
        f_minus = fn(x - h_eye[i], *args)
        hessian[i, i] = (f_plus - 2.0 * f_centre + f_minus) / (eps * eps)
        # Off-diagonal i < j.
        for j in range(i + 1, n):
            f_pp = fn(x + h_eye[i] + h_eye[j], *args)
            f_pm = fn(x + h_eye[i] - h_eye[j], *args)
            f_mp = fn(x - h_eye[i] + h_eye[j], *args)
            f_mm = fn(x - h_eye[i] - h_eye[j], *args)
            hessian[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
            hessian[j, i] = hessian[i, j]
    # Symmetrise away tiny finite-difference asymmetries.
    return 0.5 * (hessian + hessian.T)


def compute_standard_errors(
    nll_fn: Callable[..., float],
    params_tuple: ArrayLike,
    args: tuple,
    *,
    eps: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Asymptotic standard errors of MLE parameters via numerical Hessian.

    At the MLE point, the asymptotic covariance of the parameter
    estimates is approximately ``inv(Hessian of NLL)``. ``sqrt`` of its
    diagonal gives one-σ standard errors. This is the textbook
    sandwich-formula simplification valid under regularity conditions
    (smooth interior of the parameter space, well-conditioned Hessian).

    Parameters
    ----------
    nll_fn
        Negative log-likelihood function with signature
        ``nll_fn(params, *args) -> float``. ``params`` is a 1-D array.
    params_tuple
        MLE point (1-D array, ``K`` entries).
    args
        Extra positional arguments forwarded to ``nll_fn``.
    eps
        Finite-difference step. Defaults to ``finfo.eps**(1/3) ≈ 6e-6``,
        the textbook compromise between truncation and rounding errors
        for a central-difference Hessian.

    Returns
    -------
    standard_errors : ndarray, shape (K,)
        ``sqrt(diag(cov))``. Entries with non-positive variance
        (numerically ill-conditioned Hessian) come back as ``NaN``.
    covariance : ndarray, shape (K, K)
        ``inv(Hessian)`` at the MLE point.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the Hessian is exactly singular and cannot be inverted —
        typically indicates that the optimiser stopped before reaching a
        true local minimum, or that the model is non-identifiable on
        the data.
    """
    x = np.asarray(params_tuple, dtype=float).ravel()
    if eps is None:
        eps = float(np.finfo(float).eps) ** (1.0 / 3.0)

    hessian = _numerical_hessian(nll_fn, x, args, eps)
    covariance = np.linalg.inv(hessian)
    diag = np.diag(covariance)
    standard_errors = np.where(diag > 0, np.sqrt(np.abs(diag)), np.nan)
    return standard_errors, covariance


def confidence_intervals(
    params_tuple: ArrayLike,
    standard_errors: ArrayLike,
    *,
    alpha: float = 0.05,
) -> np.ndarray:
    """Symmetric Wald confidence intervals from MLE standard errors.

    Returns a ``(K, 2)`` array of ``[lower, upper]`` bounds at the
    requested confidence level.

    Parameters
    ----------
    params_tuple
        MLE estimate (1-D, length ``K``).
    standard_errors
        Output of :func:`compute_standard_errors` (length ``K``).
    alpha
        Confidence level complement: ``alpha=0.05`` gives 95 % CI.

    Returns
    -------
    ndarray, shape (K, 2)
        Each row is ``[theta_hat - z * SE, theta_hat + z * SE]`` with
        ``z = Phi^{-1}(1 - alpha/2)``.
    """
    if not 0 < alpha < 1:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - alpha / 2.0))
    theta = np.asarray(params_tuple, dtype=float).ravel()
    se = np.asarray(standard_errors, dtype=float).ravel()
    return np.column_stack([theta - z * se, theta + z * se])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_finite(arr: np.ndarray, name: str) -> None:
    """Raise a clear ``ValueError`` on NaN / inf (for estimators that need every value)."""
    n_bad = int(arr.size - np.count_nonzero(np.isfinite(arr)))
    if n_bad:
        msg = (
            f"{name} contains {n_bad} missing or non-finite value(s) (NaN/inf) out of {arr.size}; "
            "this estimator needs complete data — impute or drop them first "
            "(the Y-only estimator and the filter accept NaN as missing)."
        )
        raise ValueError(msg)


def _require_no_inf(arr: np.ndarray, name: str) -> None:
    """Raise a clear ``ValueError`` on ±inf ; NaN is allowed and means missing."""
    n_inf = int(np.isinf(arr).sum())
    if n_inf:
        msg = f"{name} contains {n_inf} infinite value(s); use NaN to mark missing data."
        raise ValueError(msg)
    if np.isnan(arr).all():
        msg = f"{name} contains no observed (non-NaN) value."
        raise ValueError(msg)


def standardise(arr: ArrayLike, *, allow_missing: bool = False) -> np.ndarray:
    """Centre and rescale ``arr`` to mean 0 / variance 1 (population stddev).

    With ``allow_missing=True``, ``NaN`` entries are treated as missing :
    the mean and standard deviation are computed on the observed values
    and the ``NaN`` are kept in place.

    Raises
    ------
    ValueError
        If the input contains infinite values, NaN values (unless
        ``allow_missing``), or has near-zero variance (``std < 1e-12``) —
        the series is constant up to numerical noise and PMM estimation
        would be ill-defined.
    """
    a = np.asarray(arr, dtype=float)
    if allow_missing:
        _require_no_inf(a, "input series")
        centred = a - np.nanmean(a)
        std = float(np.nanstd(centred, ddof=0))
    else:
        _require_finite(a, "input series")
        centred = a - a.mean()
        std = centred.std(ddof=0)
    if std < 1e-12:
        msg = f"input series has near-zero variance (std={std:.3e}); PMM estimation requires non-degenerate data."
        raise ValueError(msg)
    return centred / std


def empirical_moments(
    x: ArrayLike,
    y: ArrayLike,
) -> tuple[float, float, float, float, float]:
    """Return ``(a, b, c, d, e)`` from the empirical lag-0/lag-1 covariances.

    The mapping follows directly from Γ_PMM (`pmmforecast.models.param_pmm`):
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
    :class:`~pmmforecast.utils.exceptions.ParamPMMError`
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

    x0_arr = np.asarray(x0, dtype=float) if x0 is not None else np.asarray(empirical_moments(x_arr, y_arr), dtype=float)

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
    both given by the PMM filter recursions (:class:`PMMFilter1D`). ``Y_1``
    itself has marginal ``N(0, 1)`` since the PMM is zero-mean unit-variance.

    Implementation: the variance recursion is data-independent and converges
    geometrically, so it is run in scalars up to its fixed point ; the mean
    recursion is then a first-order linear filter (``scipy.signal.lfilter`` on
    the converged tail) and the likelihood terms are summed in one vectorised
    pass. It matches the step-by-step :class:`PMMFilter1D` computation to
    about ``1e-14`` (relative) and is roughly 250x faster at ``n = 21 600``
    (0.26 s down to 1 ms per evaluation).

    ``NaN`` entries of ``y_arr`` are missing values : they contribute
    nothing and the filter predicts through them (general Kalman pass of
    :meth:`PMMFilter1D.filter_state`, about 25 ms at ``n = 21 600``, vs
    about 1 ms for the complete-data fast path below).

    Returns ``+inf`` for tuples that fail the strict constructor or
    drive the filter to non-finite values, so the optimiser is repelled
    from the algebraic boundary.
    """
    try:
        params = ParamPMM(*params_tuple)
    except ParamPMMError:
        return np.inf

    _require_no_inf(y_arr, "y_arr")
    observed = ~np.isnan(y_arr)
    if not observed.all():
        try:
            nll_missing, min_s_yy, _ = _kalman_pass(params, y_arr, observed, record=False)
        except _TUPLE_REJECTED_EXCEPTIONS:
            return np.inf
        if not (min_s_yy > 1e-15 and np.isfinite(nll_missing)):
            return np.inf
        return float(nll_missing)

    n = y_arr.size
    a1, a2, a3, a4 = (float(v) for v in params.get_alpha_1234())
    beta_1, beta_2, beta_3 = (float(v) for v in params.get_beta_123())
    gamma_0 = params.get_gamma_0()
    mu_0 = params.get_mu_0()

    # The variance recursion does not depend on the data and converges
    # geometrically: run it in scalars until it reaches its fixed point, then
    # reuse the constant gain / innovation variance for the tail.
    gain = np.empty(n)
    s_yy = np.empty(n)
    v_prev = np.nan
    n_transient = n
    for k in range(n):
        if k == 0:
            s00, s01, s11 = float(gamma_0[0, 0]), float(gamma_0[0, 1]), float(gamma_0[1, 1])
        else:
            s00 = a1 * a1 * v_prev + beta_1
            s01 = a1 * a3 * v_prev + beta_2
            s11 = a3 * a3 * v_prev + beta_3
        if not (np.isfinite(s00) and np.isfinite(s01) and np.isfinite(s11)) or abs(s11) < 1e-300:
            return np.inf
        v = s00 - s01 * s01 / s11
        if not np.isfinite(v):
            return np.inf
        gain[k] = s01 / s11
        s_yy[k] = s11
        if k > 0 and abs(v - v_prev) <= 4e-16 * abs(v):
            n_transient = k + 1
            break
        v_prev = v
    if n_transient < n:
        tail_s11 = a3 * a3 * v + beta_3
        tail_gain = (a1 * a3 * v + beta_2) / tail_s11
        gain[n_transient:] = tail_gain
        s_yy[n_transient:] = tail_s11

    # Mean recursion e_k = phi_k e_{k-1} + u_k, with phi_k = a1 - g_k a3 and
    # u_k = g_k y_k + (a2 - g_k a4) y_{k-1}: scalar loop on the transient,
    # a constant-coefficient IIR filter on the tail.
    y_prev = np.concatenate(([0.0], y_arr[:-1]))
    forcing = gain * y_arr + (a2 - gain * a4) * y_prev
    e_filter = np.empty(n)
    e_filter[0] = gain[0] * (y_arr[0] - float(mu_0[1])) + float(mu_0[0])
    e_prev = e_filter[0]
    for k in range(1, n_transient):
        e_prev = (a1 - gain[k] * a3) * e_prev + forcing[k]
        e_filter[k] = e_prev
    if n_transient < n:
        phi = a1 - tail_gain * a3
        e_filter[n_transient:], _ = sp_signal.lfilter([1.0], [1.0, -phi], forcing[n_transient:], zi=[phi * e_prev])
    if not np.all(np.isfinite(e_filter)):
        return np.inf

    # First sample: Y_1 ~ N(0, 1). Then the prediction-error contributions.
    var_y = s_yy[1:]
    if np.any(var_y <= 1e-15) or not np.all(np.isfinite(var_y)):
        return np.inf
    m_y = a3 * e_filter[:-1] + a4 * y_arr[:-1]
    residual = y_arr[1:] - m_y
    nll = 0.5 * (float(y_arr[0]) ** 2 + np.log(2.0 * np.pi))
    nll += 0.5 * float(np.sum(residual * residual / var_y + np.log(2.0 * np.pi * var_y)))
    return float(nll)


def _draw_random_pmm_tuple(
    rng: np.random.Generator,
    *,
    bound: float = 0.7,
    max_attempts: int = 50,
) -> np.ndarray:
    """Draw a random ``(a, b, c, d, e)`` in ``[-bound, bound]^5`` that
    yields a constructible PMM. Returns the first tuple that passes
    the strict ``ParamPMM`` constructor.

    Raises ``RuntimeError`` if ``max_attempts`` failed in a row — should
    only happen with absurdly tight bounds. Default ``bound = 0.7``
    accepts ~30 % of the unit cube.
    """
    for _ in range(max_attempts):
        candidate = rng.uniform(-bound, bound, size=5)
        try:
            ParamPMM(*candidate)
        except ParamPMMError:
            continue
        return candidate
    msg = (
        f"could not draw a valid PMM tuple in [-{bound}, {bound}]^5 within "
        f"{max_attempts} attempts; consider widening the bound."
    )
    raise RuntimeError(msg)


def estimate_pmm_mle_y_only(
    y: ArrayLike,
    *,
    x0: tuple[float, float, float, float, float] | None = None,
    n_restarts: int = 1,
    method: str = "Nelder-Mead",
    max_iter: int = 2000,
    seed: int = 0,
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
        ``NaN`` marks a missing value : it is skipped by the likelihood
        (the filter predicts through it).
    x0
        Optional initial guess for the *first* restart. Defaults to a
        neutral well-conditioned PMM tuple (Tutorial 07's
        ``moderate_pmm``).
    n_restarts
        Number of optimiser restarts (default 1, no restart). The
        first restart starts from ``x0`` ; the remaining ``n_restarts -
        1`` start from random tuples drawn uniformly in
        ``[-0.7, 0.7]^5`` (and rejected if non-constructible). The
        global minimum across all restarts is retained. Recommended for
        Y-only MLE which is sensitive to local minima ; the joint MLE
        ``estimate_pmm_mle`` is much less affected.
    method, max_iter
        Forwarded to :func:`scipy.optimize.minimize`.
    seed
        RNG seed for the random restart draws (default 0). Set to
        ``None`` for a non-deterministic seed (rarely useful).

    Returns
    -------
    params, result
        MLE :class:`ParamPMM` and the underlying ``OptimizeResult`` of
        the **best** restart.

    Notes
    -----
    Identifiability: **weak**. With ``Q₁ = [[1, b], [b, 1]]``,
    ``Q₂ = [[a, e], [d, c]]`` and ``A = Q₂ Q₁⁻¹``, the law of ``Y`` (a
    Gaussian ARMA(2, 1)) depends on the tuple only through

    * ``c``,
    * ``tr A  = (a + c - b (d + e)) / (1 - b²)``,
    * ``det A = (a c - d e) / (1 - b²)``,

    since ``γ(k) = tr A · γ(k-1) - det A · γ(k-2)`` for ``k ≥ 2`` with
    ``γ(0) = 1``, ``γ(1) = c``. A 2-dimensional set of tuples therefore
    shares exactly the same likelihood ; it contains the sign flip
    ``(b, d, e) -> -(b, d, e)`` and the swap ``d <-> e``, but is much
    larger. The estimated tuple is **not interpretable** on its own ; only
    the resulting forecasts of ``Y`` are. The post-processing ``b >= 0`` is
    a cosmetic convention that selects one member of that set.

    Starting points (M2): unless ``x0`` is given, the optimiser is also
    started from an AR(1)-like tuple ``(0.5, 0.3, r, 0.3 r, 0.3 r)``, where
    ``r`` is the lag-1 autocorrelation of the standardised series clipped
    to ``[-0.999, 0.999]``, in addition to the default start and the
    ``n_restarts - 1`` random ones. On persistent series (``r`` close to 1)
    the default start otherwise converges to a spurious region whose
    likelihood can be below that of the AR(1) sub-model. A warning is
    logged if the returned fit is still worse than that sub-model.

    Raises
    ------
    ValueError
        If ``y`` is not 1-D, has fewer than 5 observed values, contains
        ``±inf``, or is constant.
    """
    y_raw = np.asarray(y, dtype=float)
    if y_raw.ndim != 1:
        msg = f"y must be 1-D, got shape {y_raw.shape}"
        raise ValueError(msg)
    _require_no_inf(y_raw, "y")
    n_observed = int(np.count_nonzero(~np.isnan(y_raw)))
    if n_observed < 5:
        msg = f"need at least 5 observed samples for Y-only MLE, got {n_observed}"
        raise ValueError(msg)
    if n_restarts < 1:
        msg = f"n_restarts must be at least 1, got {n_restarts}"
        raise ValueError(msg)
    y_arr = standardise(y_raw, allow_missing=True)

    primary_x0 = np.array([0.5, 0.3, 0.1, 0.4, 0.2]) if x0 is None else np.asarray(x0, dtype=float)

    starting_points: list[np.ndarray] = [primary_x0]
    lag1 = y_arr[1:] * y_arr[:-1]
    r = float(np.clip(np.nanmean(lag1), -0.999, 0.999)) if np.isfinite(lag1).any() else 0.0
    if x0 is None:
        ar1_start = np.array([0.5, 0.3, r, 0.3 * r, 0.3 * r])
        try:
            ParamPMM(*ar1_start)
        except ParamPMMError:
            _LOGGER.debug("AR(1)-like starting point %s is not constructible; skipped", ar1_start)
        else:
            starting_points.append(ar1_start)
    if n_restarts > 1:
        rng = np.random.default_rng(seed)
        while len(starting_points) < n_restarts:
            starting_points.append(_draw_random_pmm_tuple(rng))

    best_result: sp_opt.OptimizeResult | None = None
    best_fun = np.inf
    for k, x0_arr in enumerate(starting_points):
        label = "Y-only MLE" if n_restarts == 1 else f"Y-only MLE [restart {k + 1}/{n_restarts}]"
        result = _run_mle_optimiser(
            neg_log_likelihood_y_only,
            x0_arr,
            (y_arr,),
            method=method,
            max_iter=max_iter,
            label=label,
        )
        if float(result.fun) < best_fun:
            best_result = result
            best_fun = float(result.fun)

    assert best_result is not None  # at least one restart by construction.
    ar1_nll = neg_log_likelihood_y_only(np.array([0.0, 0.0, r, 0.0, 0.0]), y_arr)
    if np.isfinite(ar1_nll) and best_fun > ar1_nll + 1e-6:
        _LOGGER.warning(
            "Y-only MLE (NLL=%.3f) is worse than the AR(1) sub-model (NLL=%.3f, c=%.4f): "
            "the optimiser likely missed the maximum; try more restarts or another x0.",
            best_fun,
            ar1_nll,
            r,
        )
    a, b, c, d, e = best_result.x
    # Sign convention: b >= 0 (Y-only marginal is invariant under
    # (b, d, e) -> -(b, d, e)).
    if b < 0:
        b, d, e = -b, -d, -e

    try:
        params = ParamPMM(a, b, c, d, e)
    except ParamPMMError as exc:
        msg = f"Y-only MLE returned an invalid tuple {tuple(best_result.x)}: {exc}"
        raise ParamPMMError(msg) from exc
    return params, best_result
