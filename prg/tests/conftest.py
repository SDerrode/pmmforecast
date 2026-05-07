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


# ---------------------------------------------------------------------------
# Reference-tuples fixture
# ---------------------------------------------------------------------------
#
# A small zoo of constructible (a, b, c, d, e) tuples used to parametrise
# the cardinal numerical-vs-theoretical tests. Each tuple ships with a short
# rationale so the test output reads as documentation when one fails.
#
# Tuples on the algebraic boundary (det(BBt) = 0 or det(Gamma) = 0 — see the
# 12 models in Table 1 of `docs/PMCParametersAnalysis/Section4.tex`) are
# **rejected by the strict ParamPMM constructor**, so they cannot appear
# here. The boundary itself is exercised in `tutorial_06_algebraic_boundaries`.

REFERENCE_TUPLES: list[tuple[str, tuple[float, float, float, float, float], str]] = [
    (
        "showcase",
        (6 / 11, 3 / 11, 1 / 11, 10 / 11, 10 / 11),
        "Canonical headline tuple, borderline (rho(A) ~ 0.995, det(BBt) ~ 2.6e-3).",
    ),
    (
        "paper_section1",
        (0.9, -0.2, 0.04 * 0.9, -0.18, -0.58),
        "Second model of paper Section 1 (a=0.9, b=-0.2, c=ab^2, d=ab, e=ab-0.4).",
    ),
    (
        "strict_hmm",
        (0.7, 0.3, 0.7 * 0.09, 0.21, 0.21),
        "An HMM in PMM clothing (c=ab^2, d=e=ab); rank-1 A; serves as the HMM baseline.",
    ),
    (
        "moderate_pmm",
        (0.5, 0.3, 0.1, 0.4, 0.2),
        "Well-conditioned generic PMM (rho(A) ~ 0.52, det(BBt) ~ 0.62).",
    ),
    (
        "negative_b",
        (0.3, -0.4, 0.05, 0.2, 0.1),
        "Asymmetric PMM in the b<0 quadrant (rho(A) ~ 0.57, det(BBt) ~ 0.56).",
    ),
]


@pytest.fixture(
    params=REFERENCE_TUPLES,
    ids=lambda triple: triple[0],
)
def reference_pmm(request) -> tuple[str, ParamPMM, ParamPMM]:
    """Yield ``(name, pmm_params, hmm_params)`` for each reference tuple.

    The HMM analogue is constructed from ``(a, b)`` with the constraint
    ``c = a*b**2``, ``d = e = a*b``. For the ``strict_hmm`` row the two
    models coincide.
    """
    name, tup, _rationale = request.param
    pmm, hmm = check_th_pmm_hmm(*tup)
    assert pmm is not None, f"reference tuple {name!r} unexpectedly rejected"
    assert hmm is not None, f"reference tuple {name!r}: HMM analogue rejected"
    return name, pmm, hmm
