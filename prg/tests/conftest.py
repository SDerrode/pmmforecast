"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from prg.classes.param_pmm import ParamPMM, check_th_pmm_hmm

# A known-valid PMM tuple, taken from the original code base. The tuple
# corresponds to a non-degenerate model whose BBt is positive-definite and
# whose A matrix is well-conditioned, so all recursions remain stable.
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
