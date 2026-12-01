"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pmmforecast.models.param_pmm import ParamPMM, check_th_pmm_hmm
from pmmforecast.models.pmm_simulator import PMMSimulator1D
from pmmforecast.models.reference_models import REFERENCE_MODELS, ReferenceModel

# Activate coverage measurement in subprocesses spawned during the test
# run. ``coverage`` ships a ``.pth`` file in site-packages that calls
# ``coverage.process_startup()`` whenever this env var is set. Combined
# with ``parallel = true`` in pyproject.toml, every ``python -m pmmforecast.run_*``
# subprocess in test_cli.py writes its own ``.coverage.<pid>.<rnd>`` file ;
# pytest-cov runs ``coverage combine`` at end-of-session so the totals
# include CLI ``main()`` paths, lifting coverage on ``run_*.py`` from
# ~50-85 % (Python-internal only) to ~95-100 % (CLI argparse covered).
_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
os.environ.setdefault("COVERAGE_PROCESS_START", str(_PYPROJECT))

# A known-valid PMM tuple, taken from the original code base. The tuple
# corresponds to a non-degenerate model whose BBt is positive-definite and
# whose A matrix is well-conditioned, so all recursions remain stable.
# Equal to the ``showcase`` reference model below — kept here as a literal
# tuple so the legacy ``valid_pmm_tuple`` fixture stays exact-byte stable.
_VALID_PMM_TUPLE = (
    0.5454545454545454,
    0.2727272727272727,
    0.09090909090909091,
    0.9090909090909092,
    0.9090909090909092,
)


@pytest.fixture
def valid_pmm_tuple() -> tuple[float, float, float, float, float]:
    return _VALID_PMM_TUPLE


@pytest.fixture
def pmm_params(valid_pmm_tuple) -> ParamPMM:
    pmm, _ = check_th_pmm_hmm(*valid_pmm_tuple)
    assert pmm is not None and pmm.is_valid()
    return pmm


@pytest.fixture
def hmm_params(valid_pmm_tuple) -> ParamPMM:
    _, hmm = check_th_pmm_hmm(*valid_pmm_tuple)
    assert hmm is not None and hmm.is_valid()
    return hmm


# ---------------------------------------------------------------------------
# Reference-tuples fixture
# ---------------------------------------------------------------------------
#
# Sources :class:`ReferenceModel` instances from the production module
# ``pmmforecast.models.reference_models`` so the canonical zoo of test models has
# a single point of truth. Each model ships with a ``rationale`` field
# that explains the regime it exercises (showcase, paper §1, strict HMM,
# generic PMM, b<0 quadrant). Tuples on the algebraic boundary cannot
# appear there — they are rejected by the strict ``ParamPMM`` constructor
# and exercised through ``tutorial_06_algebraic_boundaries`` instead.


@pytest.fixture(
    params=list(REFERENCE_MODELS.values()),
    ids=lambda model: model.name,
)
def reference_pmm(request) -> tuple[str, ParamPMM, ParamPMM]:
    """Yield ``(name, pmm_params, hmm_params)`` for each reference model.

    The HMM analogue is constructed from ``(a, b)`` with the constraint
    ``c = a*b**2``, ``d = e = a*b``. For the ``strict_hmm`` row the two
    models coincide.
    """
    model: ReferenceModel = request.param
    pmm, hmm = check_th_pmm_hmm(*model.tuple)
    assert pmm is not None, f"reference {model.name!r} unexpectedly rejected"
    assert hmm is not None, f"reference {model.name!r}: HMM analogue rejected"
    return model.name, pmm, hmm


# ---------------------------------------------------------------------------
# Estimation / hypothesis-test helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def well_conditioned_pmm() -> ParamPMM:
    """A well-conditioned PMM for estimation/identifiability tests.

    The default ``pmm_params`` fixture uses the ``showcase`` tuple
    (``rho(A) ~ 0.995``) whose slow mixing inflates Monte-Carlo error
    bars at small ``n``. This fixture returns the ``moderate_pmm``
    reference (``rho(A) ~ 0.52``, ``det(BBt) ~ 0.62``) — the same tuple
    that appears in the README's reference-models registry.
    """
    return REFERENCE_MODELS["moderate_pmm"].to_param_pmm()


def simulate_xy(
    params: ParamPMM,
    n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a PMM trajectory of length ``n`` and return ``(X, Y)``.

    Helper used by every estimator/hypothesis-test that needs simulated
    data with a deterministic seed. Kept module-level rather than as a
    fixture so callers can vary ``n`` and ``seed`` per call.
    """
    sim = PMMSimulator1D(params, n_samples=n)
    sim.set_seed(seed)
    traj = np.array(list(sim.simulate_generator()))
    return traj[:, 0], traj[:, 1]
