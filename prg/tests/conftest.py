"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from prg.classes.param_pmm import ParamPMM, check_th_pmm_hmm
from prg.classes.reference_models import REFERENCE_MODELS, ReferenceModel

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
# ``prg.classes.reference_models`` so the canonical zoo of test models has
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
