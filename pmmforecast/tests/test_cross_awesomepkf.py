"""Cross-check of the PMM filter against awesomePKF's linear pairwise Kalman filter.

awesomePKF (https://github.com/SDerrode/awesomepkf, concept DOI
10.5281/zenodo.23081320) is an independent implementation of the Gaussian
pairwise Kalman filter ``Z_{n+1} = A Z_n + B W``. The 1-D PMM is its special
case ``dim_x = dim_y = 1``, ``B = I``, ``Var[W] = BB^T`` of the PMM. Both
libraries must therefore give the same filtered and predicted means, with and
without missing observations (awesomePKF forbids a missing first observation).

awesomePKF also accepts the PMM tuple itself, ``(sxx, syy, a, b, c, d, e)``:
the test checks that it reads ``(a, b, c, d, e)`` with the same convention as
:class:`ParamPMM` (``d`` and ``e`` are easy to swap).

Measured agreement on these models: below 1e-15; the tolerance leaves margin
for other BLAS / platforms.
"""

from __future__ import annotations

import numpy as np
import pytest

from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.models.pmm_simulator import PMMSimulator1D

awesomepkf = pytest.importorskip("awesomepkf", minversion="2.18")

_TOL = 1e-12

_TUPLES = [
    (0.5, 0.3, 0.6, 0.2, 0.4),  # d != e: catches a swapped convention
    (0.8, 0.5, 0.7, 0.35, 0.6),
    (0.2, -0.4, -0.5, 0.3, -0.1),
    (0.0, 0.0, 0.99, 0.0, 0.0),  # persistent AR(1)
]

_GAPS = {
    "complete": [],
    "scattered": [5, 6, 7, 50, 120, 121],
    "outage": list(range(200, 240)),
    "end": [297, 298, 299],
}


def _model_kwargs(name: str) -> dict:
    kwargs = awesomepkf.ModelFactoryLinear.create(name).get_params().copy()
    kwargs.pop("dim_x")
    kwargs.pop("dim_y")
    return kwargs


def _pkf_from_matrices(params: ParamPMM):
    kwargs = _model_kwargs("model_x1_y1_AQ_pairwise")
    kwargs.update(
        A=params.get_a_matrix().copy(),
        B=np.eye(2),
        mQ=params.get_bbt().copy(),
        mz0=params.get_mu_0().reshape(2, 1).copy(),
        Pz0=params.get_gamma_0().copy(),
    )
    return awesomepkf.ParamLinear(0, 1, 1, **kwargs)


def _pkf_from_tuple(tup: tuple[float, ...]):
    kwargs = _model_kwargs("model_x1_y1_Sigma_pairwise")
    kwargs.update(sxx=1.0, syy=1.0, **dict(zip("abcde", tup, strict=True)))
    return awesomepkf.ParamLinear(0, 1, 1, **kwargs)


def _run_pkf(pkf_params, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the predicted and filtered means of X from awesomePKF."""

    def data():
        for k, value in enumerate(y):
            yield k, None, np.array([[value]])

    rows = list(awesomepkf.Linear_PKF(pkf_params).process_filter(data_generator=data()))
    predicted = np.array([np.nan if row[3] is None else float(row[3].ravel()[0]) for row in rows])
    filtered = np.array([float(row[4].ravel()[0]) for row in rows])
    return predicted, filtered


def _observations(params: ParamPMM, gaps: list[int]) -> np.ndarray:
    sim = PMMSimulator1D(params, n_samples=300)
    sim.set_seed(3)
    y = np.array([tuple(v) for v in sim.simulate_generator()])[:, 1]
    y[gaps] = np.nan
    return y


@pytest.mark.parametrize("gaps", list(_GAPS), ids=list(_GAPS))
@pytest.mark.parametrize("tup", _TUPLES, ids=[str(t) for t in _TUPLES])
def test_filter_matches_awesomepkf(tup: tuple[float, ...], gaps: str) -> None:
    params = ParamPMM(*tup)
    y = _observations(params, _GAPS[gaps])
    state = PMMFilter1D(None, params, y.size).filter_state(y)

    predicted, filtered = _run_pkf(_pkf_from_matrices(params), y)

    np.testing.assert_allclose(filtered, state.mean[:, 0], rtol=0, atol=_TOL)
    np.testing.assert_allclose(predicted[1:], state.pred_mean[1:, 0], rtol=0, atol=_TOL)


@pytest.mark.parametrize("tup", _TUPLES, ids=[str(t) for t in _TUPLES])
def test_tuple_convention_matches_awesomepkf(tup: tuple[float, ...]) -> None:
    """awesomePKF's ``(sxx=1, syy=1, a, b, c, d, e)`` is the same model as ``ParamPMM``."""
    params = ParamPMM(*tup)
    pkf = _pkf_from_tuple(tup)
    np.testing.assert_allclose(pkf.A, params.get_a_matrix(), rtol=0, atol=_TOL)
    np.testing.assert_allclose(pkf.B @ pkf.mQ @ pkf.B.T, params.get_bbt(), rtol=0, atol=_TOL)

    y = _observations(params, _GAPS["scattered"])
    _, filtered = _run_pkf(pkf, y)
    state = PMMFilter1D(None, params, y.size).filter_state(y)
    np.testing.assert_allclose(filtered, state.mean[:, 0], rtol=0, atol=_TOL)
