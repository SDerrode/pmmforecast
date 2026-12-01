"""Likelihood-Ratio Test of HMM (H0) versus PMM (H1).

The HMM is the constrained subset of the PMM with ``c = a*b^2`` and
``d = e = a*b`` (Eq. (8) of the paper, Eq. (9) of the LaTeX companion §1).
Out of the five free PMM parameters, only two remain under H0, so the
LRT statistic ``-2 * (log L_HMM - log L_PMM)`` is asymptotically
distributed as ``chi^2(df=3)`` under H0.

Both ``X`` and ``Y`` must be observable. The Y-only filtering scenario
needs a Kalman/EM iteration (Tier B.3 of the scientific-content audit
backlog).

References
----------
- Wilks, S. (1938) "The large-sample distribution of the likelihood
  ratio for testing composite hypotheses", *Ann. Math. Statist.* 9.
- Casella & Berger, *Statistical Inference*, §10.3 for the regularity
  conditions of the asymptotic chi-squared approximation.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.stats as sp_stats

from pmmforecast.inference.estimation import (
    _run_mle_optimiser,
    empirical_moments,
    neg_log_likelihood_xy,
    standardise,
)
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.models.pmm_simulator import PMMSimulator1D
from pmmforecast.utils.exceptions import ParamPMMError
from pmmforecast.utils.log import get_logger

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

_LOGGER = get_logger(__name__)

# Free-parameter count difference (5 PMM − 2 HMM = 3) — used to build
# the chi^2 null distribution. Pulled out as a module-level constant so
# the magic 3 is documented in one place.
_LRT_DOF = 3
# Free-parameter counts under each hypothesis (used for AIC/BIC).
_PMM_FREE_PARAMS = 5
_HMM_FREE_PARAMS = 2


@dataclass(frozen=True)
class LRTResult:
    """Result of a Likelihood-Ratio Test of HMM (H0) vs PMM (H1).

    Attributes
    ----------
    statistic
        ``-2 * (log L_HMM - log L_PMM)``. Always ≥ 0 (PMM is a
        superset of HMM); larger means stronger evidence against H0.
    p_value
        Asymptotic p-value under H0 from ``chi^2(df=3)``.
    log_likelihood_pmm, log_likelihood_hmm
        Maximised log-likelihoods under each hypothesis.
    pmm_params, hmm_params
        MLE parameters under each hypothesis. ``hmm_params.is_hmm()``
        is True by construction.
    n_obs
        Number of joint observations ``(X_n, Y_n)`` used to compute the
        likelihoods. Stored so the :attr:`aic_pmm`, :attr:`bic_pmm`,
        :attr:`aic_hmm`, :attr:`bic_hmm` properties can produce
        information-criterion values without re-passing ``N``.
    df
        Degrees of freedom of the chi-squared null distribution.
        Always 3 in the 1-D PMM-vs-HMM case (5 PMM − 2 HMM free params).
    """

    statistic: float
    p_value: float
    log_likelihood_pmm: float
    log_likelihood_hmm: float
    pmm_params: ParamPMM
    hmm_params: ParamPMM
    n_obs: int
    df: int = _LRT_DOF

    @property
    def aic_pmm(self) -> float:
        """AIC of the unrestricted PMM fit (``2 * 5 - 2 * log L_PMM``)."""
        return 2.0 * _PMM_FREE_PARAMS - 2.0 * self.log_likelihood_pmm

    @property
    def aic_hmm(self) -> float:
        """AIC of the HMM-constrained fit (``2 * 2 - 2 * log L_HMM``)."""
        return 2.0 * _HMM_FREE_PARAMS - 2.0 * self.log_likelihood_hmm

    @property
    def bic_pmm(self) -> float:
        """BIC of the unrestricted PMM fit."""
        return float(_PMM_FREE_PARAMS * np.log(self.n_obs)) - 2.0 * self.log_likelihood_pmm

    @property
    def bic_hmm(self) -> float:
        """BIC of the HMM-constrained fit."""
        return float(_HMM_FREE_PARAMS * np.log(self.n_obs)) - 2.0 * self.log_likelihood_hmm

    @property
    def preferred_by_aic(self) -> str:
        """Return ``"PMM"`` or ``"HMM"`` depending on which has the lower AIC."""
        return "PMM" if self.aic_pmm < self.aic_hmm else "HMM"

    @property
    def preferred_by_bic(self) -> str:
        """Return ``"PMM"`` or ``"HMM"`` depending on which has the lower BIC."""
        return "PMM" if self.bic_pmm < self.bic_hmm else "HMM"


def _neg_log_likelihood_hmm(
    ab_tuple: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> float:
    """Negative log-likelihood under the HMM constraint ``c=ab^2, d=e=ab``.

    Forwards to :func:`pmmforecast.inference.estimation.neg_log_likelihood_xy` with
    the constrained 5-tuple ``(a, b, a*b**2, a*b, a*b)`` so the two
    estimators share the same Gaussian-likelihood code path.
    """
    if len(ab_tuple) != 2:
        msg = f"ab_tuple must have shape (2,), got {tuple(ab_tuple)}"
        raise ValueError(msg)
    a, b = ab_tuple
    full = np.array([a, b, a * b * b, a * b, a * b])
    return neg_log_likelihood_xy(full, x_arr, y_arr)


def _fit_pmm_mle(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    pmm_x0: tuple[float, float, float, float, float] | None,
    *,
    method: str,
    max_iter: int,
) -> tuple[ParamPMM, float]:
    """Fit the unrestricted PMM by MLE; return ``(params, log_likelihood)``."""
    pmm_x0_arr = (
        np.asarray(pmm_x0, dtype=float)
        if pmm_x0 is not None
        else np.asarray(empirical_moments(x_arr, y_arr), dtype=float)
    )
    result = _run_mle_optimiser(
        neg_log_likelihood_xy,
        pmm_x0_arr,
        (x_arr, y_arr),
        method=method,
        max_iter=max_iter,
        label="PMM MLE",
    )
    try:
        params = ParamPMM(*result.x)
    except ParamPMMError as exc:
        msg = f"PMM MLE returned an invalid tuple {tuple(result.x)}: {exc}"
        raise ParamPMMError(msg) from exc
    return params, -float(result.fun)


def _fit_hmm_mle(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    hmm_x0: tuple[float, float] | None,
    *,
    method: str,
    max_iter: int,
) -> tuple[ParamPMM, float]:
    """Fit the HMM-constrained model (2 free params) by MLE."""
    if hmm_x0 is not None:
        hmm_x0_arr = np.asarray(hmm_x0, dtype=float)
    else:
        a_m, b_m, *_ = empirical_moments(x_arr, y_arr)
        hmm_x0_arr = np.array([a_m, b_m])
    result = _run_mle_optimiser(
        _neg_log_likelihood_hmm,
        hmm_x0_arr,
        (x_arr, y_arr),
        method=method,
        max_iter=max_iter,
        label="HMM MLE",
    )
    a_h, b_h = result.x
    params = ParamPMM(a_h, b_h, a_h * b_h * b_h, a_h * b_h, a_h * b_h)
    return params, -float(result.fun)


def likelihood_ratio_test_hmm_vs_pmm(
    x: ArrayLike,
    y: ArrayLike,
    *,
    pmm_x0: tuple[float, float, float, float, float] | None = None,
    hmm_x0: tuple[float, float] | None = None,
    method: str = "Nelder-Mead",
    max_iter: int = 2000,
) -> LRTResult:
    """Likelihood-ratio test of HMM (H0) vs PMM (H1) on observed (X, Y).

    Fits both an unrestricted PMM and an HMM-constrained model by
    maximum likelihood, then computes the asymptotic chi-squared
    p-value with ``df=3``.

    Parameters
    ----------
    x, y
        Observed state and observation trajectories. Auto-standardised
        to mean 0 / variance 1 (the PMM is defined as zero-mean
        unit-variance).
    pmm_x0, hmm_x0
        Optional initial guesses. Default to the moments estimator and
        its projection onto the HMM manifold.
    method, max_iter
        Forwarded to ``scipy.optimize.minimize``. ``Nelder-Mead`` is
        the default because it tolerates the +∞ wall at the PMM
        boundary; ``L-BFGS-B`` is faster but assumes finite gradients.

    Returns
    -------
    :class:`LRTResult`
        The statistic, the p-value, both fitted models and their
        log-likelihoods.

    Notes
    -----
    The asymptotic chi-squared approximation requires the data to be
    long enough for the MLE to be close to its asymptotic Gaussian
    distribution. For short series (``n < 200``) prefer the bootstrap
    alternative — see :func:`bootstrap_lrt_p_value` and Tutorial 08.
    """
    x_arr = standardise(np.asarray(x, dtype=float))
    y_arr = standardise(np.asarray(y, dtype=float))
    if x_arr.shape != y_arr.shape:
        msg = "x and y must have the same length"
        raise ValueError(msg)
    if x_arr.size < 5:
        msg = f"need at least 5 samples for LRT, got {x_arr.size}"
        raise ValueError(msg)

    pmm_params, log_l_pmm = _fit_pmm_mle(
        x_arr,
        y_arr,
        pmm_x0,
        method=method,
        max_iter=max_iter,
    )
    hmm_params, log_l_hmm = _fit_hmm_mle(
        x_arr,
        y_arr,
        hmm_x0,
        method=method,
        max_iter=max_iter,
    )

    statistic = float(2.0 * (log_l_pmm - log_l_hmm))
    p_value = float(sp_stats.chi2.sf(statistic, df=_LRT_DOF))

    return LRTResult(
        statistic=statistic,
        p_value=p_value,
        log_likelihood_pmm=log_l_pmm,
        log_likelihood_hmm=log_l_hmm,
        pmm_params=pmm_params,
        hmm_params=hmm_params,
        n_obs=int(x_arr.size),
    )


def _bootstrap_iteration(
    args: tuple[ParamPMM, int, int, str, int],
) -> float:
    """One bootstrap iteration: simulate from ``null_params`` and
    return the LRT statistic on the synthetic trajectory.

    Module-level (not a closure) so it can be pickled and dispatched
    to a :class:`ProcessPoolExecutor` worker. Returns ``np.nan`` on a
    failed iteration so the caller can drop it from the average.
    """
    null_params, n, sim_seed, method, max_iter = args
    sim = PMMSimulator1D(null_params, n_samples=n)
    sim.set_seed(sim_seed)
    traj = np.array(list(sim.simulate_generator()))
    try:
        res = likelihood_ratio_test_hmm_vs_pmm(
            traj[:, 0],
            traj[:, 1],
            method=method,
            max_iter=max_iter,
        )
    except (ParamPMMError, ValueError):
        return float("nan")
    return res.statistic


def bootstrap_lrt_p_value(
    x: ArrayLike,
    y: ArrayLike,
    *,
    n_bootstrap: int = 200,
    seed: int = 0,
    n_jobs: int = 1,
    method: str = "Nelder-Mead",
    max_iter: int = 2000,
) -> tuple[float, float, np.ndarray]:
    """Parametric-bootstrap p-value for HMM-vs-PMM, robust on short series.

    Algorithm:

    1. Compute the observed LRT statistic ``T_obs`` via
       :func:`likelihood_ratio_test_hmm_vs_pmm`.
    2. Fit the HMM-constrained model to the data; call it
       ``hmm_null``.
    3. Simulate ``n_bootstrap`` synthetic trajectories from
       ``hmm_null``; recompute the LRT statistic on each.
    4. The bootstrap p-value is the fraction of simulated statistics
       at least as extreme as ``T_obs``.

    Parameters
    ----------
    x, y
        Observed (X, Y) trajectory.
    n_bootstrap
        Number of synthetic trajectories under the HMM null.
    seed
        Master RNG seed; each iteration draws an independent sub-seed.
    n_jobs
        Number of parallel processes (default 1, sequential). Set to
        ``-1`` to use all available CPUs. Each iteration is
        embarrassingly parallel — a 4-core box gets a ~3.5× speedup
        on the default ``n_bootstrap=200``.
    method, max_iter
        Forwarded to :func:`scipy.optimize.minimize`.

    Returns
    -------
    t_obs, p_value, t_bootstrap_array
        The observed statistic, the bootstrap p-value, and the array
        of bootstrap statistics (with NaN for failed iterations) so
        callers can plot the null distribution.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = x_arr.size

    obs_result = likelihood_ratio_test_hmm_vs_pmm(
        x_arr,
        y_arr,
        method=method,
        max_iter=max_iter,
    )
    t_obs = obs_result.statistic
    null_params = obs_result.hmm_params

    rng = np.random.default_rng(seed)
    sim_seeds = rng.integers(0, 2**31 - 1, size=n_bootstrap, dtype=np.int64)
    iter_args = [(null_params, n, int(s), method, max_iter) for s in sim_seeds]

    if n_jobs == 1:
        t_boot = np.array([_bootstrap_iteration(a) for a in iter_args])
    else:
        # ProcessPoolExecutor handles n_jobs=-1 by falling back to
        # os.cpu_count() when max_workers is None.
        max_workers = None if n_jobs < 0 else n_jobs
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            t_boot = np.array(list(ex.map(_bootstrap_iteration, iter_args)))

    n_failed = int(np.sum(np.isnan(t_boot)))
    if n_failed:
        _LOGGER.warning(
            "%d / %d bootstrap iterations failed and are dropped",
            n_failed,
            n_bootstrap,
        )
    valid = t_boot[~np.isnan(t_boot)]
    if valid.size == 0:
        msg = "all bootstrap iterations failed; cannot compute p-value"
        raise RuntimeError(msg)
    p_value = float(np.mean(valid >= t_obs))
    return t_obs, p_value, t_boot
