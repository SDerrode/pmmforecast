"""Exception hierarchy for the pmmforecast package.

The package follows a *hybrid* error policy:

* **Validators raise.** Constructing a :class:`~pmmforecast.models.param_pmm.ParamPMM`
  with a degenerate or non-positive-definite tuple raises
  :class:`ParamPMMError`. Loading a malformed TOML config raises
  :class:`ConfigError`.

* **Computation logs and degrades.** Numerical helpers
  (:func:`~pmmforecast.models.param_pmm.check_th_pmm_hmm`, the grid scan, the
  Monte-Carlo loops in ``run_*.py``) catch the typed exception, log it at
  ``WARNING`` level via the package logger and continue with the next item.

This way a research script can stay running over a 5-D grid even when a
handful of degenerate tuples slip in, while a notebook user gets an
immediate, informative traceback when they ask for an invalid model.
"""


class PMMError(Exception):
    """Base class for every domain-level error raised by pmmforecast."""


class ParamPMMError(PMMError, ValueError):
    """The five-tuple ``(a, b, c, d, e)`` does not define a valid PMM.

    Raised by :class:`~pmmforecast.models.param_pmm.ParamPMM` when:

    * ``b == ±1`` (the recursion divides by ``1 - b**2``);
    * ``c == ±1`` (would force ``alpha_3 = beta_3 = 0``);
    * the covariance matrix ``Gamma`` is not positive-definite;
    * ``Q_1`` is singular (``A = Q_2 Q_1^{-1}`` ill-defined);
    * ``BBt`` is not positive-definite;
    * ``sqrtm(BBt)`` reports a residual error above ``EPS``.
    """


class NumericError(PMMError, FloatingPointError):
    """A NaN/Inf has been produced by a filter / predictor recursion.

    Indicates that the model's ``A``/``BBt`` are too ill-conditioned for
    finite-precision propagation. The offending step's index is included in
    the message so the call site can decide whether to abort or retry with a
    smaller horizon.
    """


class ConvergenceError(PMMError, RuntimeError):
    """A sanity check on convergence has failed.

    Currently raised when the filtering MSE strictly increases past the
    warm-up region or exceeds the marginal variance ``1.0`` — both of which
    contradict the analytic results of the paper and indicate a numerical
    blow-up.
    """


class ConfigError(PMMError, ValueError):
    """A TOML session config is malformed or fails validation.

    Carries the offending section/key in the message so the user knows where
    to look in their session file.
    """
