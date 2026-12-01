"""Parameters of a stationary 1D Pairwise Markov Model with zero mean and unit variance.

The model is fully specified by the five-tuple (a, b, c, d, e). The covariance
matrix of (X_1, Y_1, X_2, Y_2)^T is

    Gamma = [[1, b, a, d],
             [b, 1, e, c],
             [a, e, 1, b],
             [d, c, b, 1]].

The Hidden Markov Model (HMM) corresponds to the special case
    c = a*b**2,  d = a*b,  e = a*b.

Construction is *strict*: a degenerate or non-positive-definite tuple raises
:class:`~pmmforecast.utils.exceptions.ParamPMMError`. Use
:func:`check_th_pmm_hmm` (or wrap a constructor call in ``try/except``) when
sweeping parameters and you need to *skip* invalid points instead of aborting.
"""

from __future__ import annotations

import pickle
import pprint
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import scipy as sp
from scipy import linalg as LA

from pmmforecast.utils.exceptions import ParamPMMError
from pmmforecast.utils.log import get_logger

_PP = pprint.PrettyPrinter(width=100)
_LOGGER = get_logger(__name__)

# Degeneracy warning thresholds. Models passing construction but tripping any
# of these limits stay usable; they are flagged at WARNING level so the user
# can spot ill-conditioned cases in long Monte-Carlo sweeps.
_DET_BBT_WARN_BELOW = 1e-12
_COND_A_WARN_ABOVE = 1e8
_SPECTRAL_RADIUS_WARN_ABOVE = 0.99


def check_cov_matrix(matrix: np.ndarray) -> bool:
    """Return True if ``matrix`` is a valid (real, positive-definite) covariance matrix.

    Uses :func:`numpy.linalg.eigvalsh` rather than the generic
    :func:`scipy.linalg.eig`: a covariance matrix is symmetric by
    definition, so ``eigvalsh`` is both numerically more accurate (it
    exploits symmetry) and faster (~2x) and the eigenvalues are
    guaranteed real, removing the need for a real/complex check.
    """
    if not np.allclose(matrix, matrix.T, atol=1e-12):
        return False
    return bool(np.all(np.linalg.eigvalsh(matrix) > 0.0))


def check_th_pmm_hmm(
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
) -> tuple[ParamPMM | None, ParamPMM | None]:
    """Return ``(param_pmm, param_hmm)`` if both models are theoretically valid.

    The HMM is built from the same ``(a, b)`` with the constraint
    ``c = a*b**2``, ``d = a*b``, ``e = a*b``. Returns ``(None, None)`` and logs
    a ``WARNING`` if either model fails to construct (e.g. ``b == ±1``,
    non-PD covariance). Use this in grid scans where the natural mode is to
    skip bad tuples; use the constructor directly when an exception is the
    appropriate response.
    """
    try:
        param_pmm = ParamPMM(a, b, c, d, e)
        param_hmm = ParamPMM(a, b, a * b * b, a * b, a * b)
    except ParamPMMError as exc:
        _LOGGER.warning(
            "skipping invalid tuple (a=%g, b=%g, c=%g, d=%g, e=%g): %s",
            a,
            b,
            c,
            d,
            e,
            exc,
        )
        return None, None
    return param_pmm, param_hmm


class ParamPMM:
    """Covariance matrix of a 1D PMM with zero mean and unit variance.

    Parameters ``(a, b, c, d, e)`` are independent covariances; see the module
    docstring for the matrix layout. The full set of derived quantities
    (transition matrix ``A``, noise covariance ``BBt``, ``B`` factor, initial
    law) is computed at construction time. **A degenerate or non-PD tuple
    raises** :class:`~pmmforecast.utils.exceptions.ParamPMMError`.
    """

    def __init__(self, a: float, b: float, c: float, d: float, e: float) -> None:
        self._a = a
        self._b = b
        self._c = c
        self._d = d
        self._e = e

        # b = ±1 makes Q_2^{-1} (which divides by 1 - b^2) undefined.
        if self._b == 1.0 or self._b == -1.0:
            raise ParamPMMError(f"b must not equal ±1 (got b={self._b}); the recursion divides by 1 - b**2.")
        # c = ±1 leads to alpha_3 = beta_3 = 0 and the MSE recursion degenerates.
        if self._c == 1.0 or self._c == -1.0:
            raise ParamPMMError(f"c must not equal ±1 (got c={self._c}); would force alpha_3 = beta_3 = 0.")

        self._set_gamma()
        self._set_initial_law()
        self._set_noise_uv()
        self._set_a_bbt()
        self._warn_on_degeneracy()

    # ------------------------------------------------------------------ getters

    def get_a(self) -> float:
        return self._a

    def get_b(self) -> float:
        return self._b

    def get_c(self) -> float:
        return self._c

    def get_d(self) -> float:
        return self._d

    def get_e(self) -> float:
        return self._e

    def get_gamma(self) -> np.ndarray:
        return self._gamma

    def get_a_matrix(self) -> np.ndarray:
        return self._a_matrix

    def get_a_row_xy(self) -> np.ndarray:
        return self._a_matrix[:, 0]

    def get_a_col_xy(self) -> np.ndarray:
        return self._a_matrix[:, 0][:, np.newaxis]

    def get_a_row_uv(self) -> np.ndarray:
        return self._a_matrix[:, 1]

    def get_a_col_uv(self) -> np.ndarray:
        return self._a_matrix[:, 1][:, np.newaxis]

    def get_b_matrix(self) -> np.ndarray:
        return self._b_matrix

    def get_bbt(self) -> np.ndarray:
        return self._bbt

    def get_q1(self) -> np.ndarray:
        return self._q1

    def get_q2(self) -> np.ndarray:
        return self._q2

    def get_mu_0(self) -> np.ndarray:
        return self._mu_0

    def get_gamma_0(self) -> np.ndarray:
        return self._gamma_0

    def get_mu_noise(self) -> np.ndarray:
        return self._mu_noise

    def get_gamma_noise(self) -> np.ndarray:
        return self._gamma_noise

    def get_alpha_1(self) -> float:
        return self._a_matrix[0, 0]

    def get_alpha_2(self) -> float:
        return self._a_matrix[0, 1]

    def get_alpha_3(self) -> float:
        return self._a_matrix[1, 0]

    def get_alpha_4(self) -> float:
        return self._a_matrix[1, 1]

    def get_alpha_1234(self) -> tuple[float, float, float, float]:
        return self.get_alpha_1(), self.get_alpha_2(), self.get_alpha_3(), self.get_alpha_4()

    def get_beta_1(self) -> float:
        return self._bbt[0, 0]

    def get_beta_2(self) -> float:
        return self._bbt[0, 1]

    def get_beta_3(self) -> float:
        return self._bbt[1, 1]

    def get_beta_123(self) -> tuple[float, float, float]:
        return self.get_beta_1(), self.get_beta_2(), self.get_beta_3()

    # ------------------------------------------------------------------ predicates

    def is_valid(self) -> bool:
        """Always ``True`` for a constructed instance.

        Kept for backwards compatibility with callers that still ask before
        using the model. Since v0.4.0 the constructor raises
        :class:`~pmmforecast.utils.exceptions.ParamPMMError` on invalid tuples, so a
        successful ``ParamPMM(...)`` already guarantees validity.
        """
        return True

    def is_hmm(self) -> bool:
        return self._c == self._a * self._b * self._b and self._d == self._a * self._b and self._e == self._a * self._b

    # ------------------------------------------------------------------ string helpers

    def get_abcde(self) -> tuple[float, float, float, float, float]:
        return self._a, self._b, self._c, self._d, self._e

    def get_abcde_str(self) -> str:
        return (
            f"a={round(self._a, 2)}, b={round(self._b, 2)}, "
            f"c={round(self._c, 2)}, d={round(self._d, 2)}, e={round(self._e, 2)}"
        )

    def get_abcde_str_full(self) -> str:
        return f"a={self._a}, b={self._b}, c={self._c}, d={self._d}, e={self._e}"

    def __repr__(self) -> str:
        return (
            "Gamma = "
            + _PP.pformat(self._gamma)
            + "\nA = "
            + _PP.pformat(self._a_matrix)
            + "\nBBt = "
            + _PP.pformat(self._bbt)
        )

    # ------------------------------------------------------------------ generators

    def power_a_generator(self, n: int) -> Iterator[np.ndarray]:
        """Yield A, A^2, ..., A^n."""
        a_matrix = self._a_matrix.copy()
        yield a_matrix
        for _ in range(1, n):
            a_matrix = a_matrix.dot(self._a_matrix)
            yield a_matrix

    # ------------------------------------------------------------------ internals

    def _set_gamma(self) -> None:
        self._gamma = np.array(
            [
                [1.0, self._b, self._a, self._d],
                [self._b, 1.0, self._e, self._c],
                [self._a, self._e, 1.0, self._b],
                [self._d, self._c, self._b, 1.0],
            ]
        )
        if not check_cov_matrix(self._gamma):
            raise ParamPMMError(
                f"Gamma is not positive-definite for the tuple "
                f"(a={self._a}, b={self._b}, c={self._c}, d={self._d}, e={self._e})."
            )
        self._q1 = self._gamma[0:2, 0:2]
        self._q2 = self._gamma[2:4, 0:2]

    def _set_initial_law(self) -> None:
        self._mu_0 = np.array([0.0, 0.0])
        self._gamma_0 = np.array([[1.0, self._b], [self._b, 1.0]])

    def _set_noise_uv(self) -> None:
        self._mu_noise = np.array([0.0, 0.0])
        self._gamma_noise = np.array([[1.0, 0.0], [0.0, 1.0]])

    def _set_a_bbt(self) -> None:
        # Transition matrix A = Q_2 * Q_1^{-1}.
        # Escalate only numerical warnings (RuntimeWarning / LinAlgWarning).
        # On a singular Q_1 we fall back to a least-squares solve via pinv,
        # log a WARNING, and continue.
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=RuntimeWarning)
                warnings.filterwarnings("error", category=sp.linalg.LinAlgWarning)
                inv_q1 = sp.linalg.inv(self._q1, check_finite=True)
            self._a_matrix = self._q2.dot(inv_q1)
        except (LA.LinAlgError, RuntimeWarning, sp.linalg.LinAlgWarning) as exc:
            _LOGGER.warning(
                "scipy.linalg.inv(Q_1) failed (%s); falling back to pinv.",
                exc,
            )
            try:
                inv_q1 = sp.linalg.pinv(self._q1)
                self._a_matrix = self._q2.dot(inv_q1)
            except LA.LinAlgError as exc2:
                raise ParamPMMError(f"Q_1 is too ill-conditioned for both inv and pinv: {exc2}") from exc2

        # Noise covariance BBt = Q_1 - A Q_2^T.
        self._bbt = self._q1 - self._a_matrix.dot(np.transpose(self._q2))
        if not check_cov_matrix(self._bbt):
            raise ParamPMMError(
                "BBt is not positive-definite for "
                f"(a={self._a}, b={self._b}, c={self._c}, d={self._d}, e={self._e}); "
                f"BBt={self._bbt.tolist()}"
            )

        # Square-root factor B such that B @ B.T == BBt.
        # Cholesky (lower-triangular L with L L^T = BBt) is the standard
        # choice for sampling: faster than the symmetric matrix square
        # root (sqrtm) and numerically more stable. The simulator only
        # needs *any* factor whose self-product is BBt, not specifically
        # the symmetric one. ``check_cov_matrix(self._bbt)`` above
        # guarantees Cholesky cannot fail under regular operation; the
        # try/except is a safety net for borderline numerical regimes.
        try:
            self._b_matrix = np.linalg.cholesky(self._bbt)
        except np.linalg.LinAlgError as exc:
            raise ParamPMMError(
                f"Cholesky(BBt) failed despite passing PD check: {exc}",
            ) from exc

    def _warn_on_degeneracy(self) -> None:
        """Log WARNINGs when the model is borderline numerically usable.

        Models that pass construction but trigger any of these checks are
        still returned to the caller (the recursions might still converge,
        depending on the exact use); the caller is just notified that the
        model is in a danger zone.
        """
        det_bbt = float(np.linalg.det(self._bbt))
        if abs(det_bbt) < _DET_BBT_WARN_BELOW:
            _LOGGER.warning(
                "BBt nearly singular (det=%.3e) for tuple (%g, %g, %g, %g, %g)",
                det_bbt,
                self._a,
                self._b,
                self._c,
                self._d,
                self._e,
            )

        # cond(A) on an HMM is mathematically infinite: the constraint
        # c = a*b^2, d = e = a*b makes A rank-1 by construction. Skip the
        # warning in that case to avoid spamming every HMM run.
        if not self.is_hmm():
            cond_a = float(np.linalg.cond(self._a_matrix))
            if cond_a > _COND_A_WARN_ABOVE:
                _LOGGER.warning(
                    "A is ill-conditioned (cond=%.3e) for tuple (%g, %g, %g, %g, %g)",
                    cond_a,
                    self._a,
                    self._b,
                    self._c,
                    self._d,
                    self._e,
                )

        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(self._a_matrix))))
        if spectral_radius > _SPECTRAL_RADIUS_WARN_ABOVE:
            _LOGGER.warning(
                "|eig(A)|_max=%.4f close to 1 → slow mixing for tuple (%g, %g, %g, %g, %g)",
                spectral_radius,
                self._a,
                self._b,
                self._c,
                self._d,
                self._e,
            )


_PARAM_PICKLE_WARNING = (
    "loading pickle data from {path!s}: pickle can execute arbitrary "
    "code on load; only open files you produced yourself or trust. Set "
    "PYTHONWARNINGS=ignore::UserWarning to silence."
)


def _load_pickle_with_warning(path: str | Path) -> Any:
    """Open ``path`` for ``pickle.load`` after emitting a UserWarning.

    Centralises the security warning text used by
    :class:`ParamPMMGenerator` and (in spirit) by
    :meth:`pmmforecast.analysis.grid_analysis.GridAnalysis.from_lzma`.
    """
    warnings.warn(
        _PARAM_PICKLE_WARNING.format(path=path),
        UserWarning,
        stacklevel=3,
    )
    with Path(path).open("rb") as f:
        return pickle.load(f)


class ParamPMMGenerator:
    """Generator yielding a sequence of ``ParamPMM`` instances.

    Three sources are supported:

    * ``param=(a, b, c, d, e)`` — yields a single model.
    * ``param_set_number=k`` — yields one of the hardcoded reference tuples.
    * ``filename="path.pkl"`` — yields one model per tuple in
      ``pickle.load(filename)['ListeTupleOK']``.

    .. warning::

        The ``filename=`` path deserialises a pickle. Pickle files can
        execute arbitrary code on load — **only open files you produced
        yourself** or that you obtained from a trusted source. The class
        issues a :class:`UserWarning` whenever it falls back to that
        path, with the file's location.
    """

    _PRESETS: ClassVar[dict] = {
        0: lambda: (0.9, -0.2, 0.9 * (-0.2) ** 2, 0.9 * -0.2, 0.9 * -0.2 - 0.4),
        1: lambda: (0.9, -0.2, 0.9 * (-0.2) ** 2, 0.9 * -0.2 - 0.2, 0.9 * -0.2 - 0.4),
    }

    def __init__(
        self,
        filename: str | None = None,
        param: tuple[float, float, float, float, float] | None = None,
        param_set_number: int | None = None,
    ) -> None:
        self.filename = filename
        self.param = param
        self.param_set_number = param_set_number

    def get_n_models(self) -> int:
        if self.param is not None:
            return 1
        if self.param_set_number is not None:
            return 1
        if self.filename is not None:
            payload = _load_pickle_with_warning(self.filename)
            return len(payload["ListeTupleOK"])
        return 0

    def iter_params(self) -> Iterator[ParamPMM]:
        if self.param is not None:
            yield ParamPMM(*self.param)
            return
        if self.param_set_number is not None:
            preset = self._PRESETS.get(self.param_set_number)
            if preset is None:
                raise KeyError(f"Unknown preset number: {self.param_set_number!r}")
            yield ParamPMM(*preset())
            return
        if self.filename is not None:
            payload = _load_pickle_with_warning(self.filename)
            for tup in payload["ListeTupleOK"]:
                yield ParamPMM(*tup)
            return
