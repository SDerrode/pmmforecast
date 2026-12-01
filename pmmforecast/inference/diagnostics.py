"""Goodness-of-fit diagnostics for a fitted PMM.

The PMM is well-specified iff the **innovations**
``w_n = z_n - A z_{n-1}`` are i.i.d. ``N(0, BBᵀ)``. This module
exposes three classical tests on those innovations:

* :func:`compute_innovations` — extract the standardised innovation
  series from observed ``(X, Y)`` under a fitted ``ParamPMM``.
* :func:`ljung_box_test` — autocorrelation test (Ljung 1978). H0:
  innovations are white. Small p-value ⇒ residual autocorrelation,
  i.e. the PMM is mis-specified.
* :func:`jarque_bera_test` — normality test on the marginal innovations.
  H0: innovations are Gaussian. Small p-value ⇒ heavy tails or skew,
  i.e. the Gaussian assumption is violated.
* :func:`pmm_goodness_of_fit` — convenience wrapper that runs both
  tests and packages everything into a :class:`GoodnessOfFitResult`.

The diagnostics are most informative when applied to **simulated PMM
data** (where they should pass) and to **real / mis-specified data**
(where they should reject the null) — see Tutorial 10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.stats as sp_stats

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from pmmforecast.models.param_pmm import ParamPMM

__all__ = [
    "GoodnessOfFitResult",
    "compute_innovations",
    "jarque_bera_test",
    "ljung_box_test",
    "pmm_goodness_of_fit",
]


@dataclass(frozen=True)
class GoodnessOfFitResult:
    """Bundle of goodness-of-fit p-values for a fitted PMM.

    Attributes
    ----------
    innovations
        Whitened innovation series ``BBᵀ^{-1/2} (z_n - A z_{n-1})`` of
        shape ``(n-1, 2)``. Should be i.i.d. ``N(0, I_2)`` under H0.
    ljung_box_x_p
        p-value of the Ljung-Box autocorrelation test on the X
        component of the innovations.
    ljung_box_y_p
        idem for Y.
    jarque_bera_x_p
        p-value of the Jarque-Bera normality test on X.
    jarque_bera_y_p
        idem for Y.
    n_lags
        Number of lags used in the Ljung-Box test.
    n_obs
        Length of the innovation series (``= len(x) - 1``).
    """

    innovations: np.ndarray
    ljung_box_x_p: float
    ljung_box_y_p: float
    jarque_bera_x_p: float
    jarque_bera_y_p: float
    n_lags: int
    n_obs: int

    def is_well_specified(self, alpha: float = 0.05) -> bool:
        """All four p-values above ``alpha`` ⇒ no detectable mis-specification."""
        return (
            self.ljung_box_x_p > alpha
            and self.ljung_box_y_p > alpha
            and self.jarque_bera_x_p > alpha
            and self.jarque_bera_y_p > alpha
        )


def compute_innovations(
    x: ArrayLike,
    y: ArrayLike,
    params: ParamPMM,
) -> np.ndarray:
    """Whitened innovations ``BBᵀ^{-1/2} (z_n - A z_{n-1})`` for n ≥ 2.

    Under a well-specified PMM the rows are i.i.d. ``N(0, I_2)``. The
    series is standardised internally to mean 0 / variance 1 to match
    the PMM's zero-mean unit-variance assumption.

    Parameters
    ----------
    x, y
        Observed state and observation trajectories, equal length.
    params
        Fitted :class:`ParamPMM`.

    Returns
    -------
    ndarray, shape ``(n-1, 2)``
        Whitened innovations. The first observation ``z_1`` is dropped
        because it has no "previous" state to subtract.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape:
        msg = f"x and y must have the same shape, got {x_arr.shape} vs {y_arr.shape}"
        raise ValueError(msg)
    if x_arr.ndim != 1:
        msg = f"x must be 1-D, got shape {x_arr.shape}"
        raise ValueError(msg)
    if x_arr.size < 2:
        msg = f"need at least 2 samples for innovations, got {x_arr.size}"
        raise ValueError(msg)
    n_bad = int(np.count_nonzero(~np.isfinite(x_arr)) + np.count_nonzero(~np.isfinite(y_arr)))
    if n_bad:
        msg = (
            f"x / y contain {n_bad} missing or non-finite value(s); the diagnostics need complete data "
            "(the Y-only estimator and the filter accept NaN as missing)."
        )
        raise ValueError(msg)

    # Standardise to match the PMM's unit-variance convention.
    x_std = (x_arr - x_arr.mean()) / x_arr.std(ddof=0)
    y_std = (y_arr - y_arr.mean()) / y_arr.std(ddof=0)
    z = np.column_stack([x_std, y_std])

    a_matrix = params.get_a_matrix()
    bbt = params.get_bbt()
    # Whitening factor: B such that B B^T = BBt; inv(B) is the whitener.
    b_factor = np.linalg.cholesky(bbt)
    b_inv = np.linalg.inv(b_factor)

    raw_innov = z[1:] - z[:-1] @ a_matrix.T  # (n-1, 2)
    return raw_innov @ b_inv.T


def ljung_box_test(series: ArrayLike, n_lags: int = 10) -> float:
    """Ljung-Box test of joint zero autocorrelation up to ``n_lags``.

    Returns the p-value under H0 (i.i.d. white-noise series). The test
    statistic is ``Q = n(n+2) Σ_{k=1}^{L} ρ_k² / (n-k)`` where ``ρ_k``
    is the lag-k empirical autocorrelation. Under H0, ``Q ~ χ²(L)``.

    Parameters
    ----------
    series
        1-D array of (residuals or) values to test.
    n_lags
        Number of lags; default 10. Choose roughly ``min(20, n/5)`` for
        moderate-length series.
    """
    arr = np.asarray(series, dtype=float).ravel()
    n = arr.size
    if n < n_lags + 2:
        msg = f"need at least {n_lags + 2} samples for {n_lags} lags, got {n}"
        raise ValueError(msg)

    arr = arr - arr.mean()
    var = float(np.dot(arr, arr) / n)
    if var < 1e-12:
        msg = "series has near-zero variance; Ljung-Box undefined"
        raise ValueError(msg)

    rho = np.zeros(n_lags)
    for k in range(1, n_lags + 1):
        rho[k - 1] = float(np.dot(arr[: n - k], arr[k:]) / (n * var))

    weights = n * (n + 2.0) / (n - np.arange(1, n_lags + 1))
    q_stat = float(np.sum(weights * rho * rho))
    return float(sp_stats.chi2.sf(q_stat, df=n_lags))


def jarque_bera_test(series: ArrayLike) -> float:
    """Jarque-Bera test of normality (skewness + excess kurtosis).

    Returns the p-value under H0 (Gaussian distribution). Statistic:
    ``JB = (n/6) (S² + (K - 3)² / 4)`` where ``S`` and ``K`` are the
    empirical skewness and kurtosis. Under H0, ``JB ~ χ²(2)``.
    """
    arr = np.asarray(series, dtype=float).ravel()
    n = arr.size
    if n < 4:
        msg = f"need at least 4 samples for Jarque-Bera, got {n}"
        raise ValueError(msg)
    # scipy.stats.jarque_bera returns a NamedTuple (statistic, pvalue) on
    # all supported versions.
    return float(sp_stats.jarque_bera(arr).pvalue)


def pmm_goodness_of_fit(
    x: ArrayLike,
    y: ArrayLike,
    params: ParamPMM,
    *,
    n_lags: int = 10,
) -> GoodnessOfFitResult:
    """Run the full goodness-of-fit suite for a fitted PMM.

    Combines :func:`compute_innovations` with the Ljung-Box and
    Jarque-Bera tests on each of the two innovation components.
    The :meth:`GoodnessOfFitResult.is_well_specified` shortcut returns
    True when all four p-values exceed ``alpha`` (default 0.05).

    Parameters
    ----------
    x, y
        Observed trajectory.
    params
        Fitted :class:`ParamPMM`.
    n_lags
        Lag count for the Ljung-Box test (default 10).
    """
    innovations = compute_innovations(x, y, params)
    return GoodnessOfFitResult(
        innovations=innovations,
        ljung_box_x_p=ljung_box_test(innovations[:, 0], n_lags=n_lags),
        ljung_box_y_p=ljung_box_test(innovations[:, 1], n_lags=n_lags),
        jarque_bera_x_p=jarque_bera_test(innovations[:, 0]),
        jarque_bera_y_p=jarque_bera_test(innovations[:, 1]),
        n_lags=n_lags,
        n_obs=innovations.shape[0],
    )
