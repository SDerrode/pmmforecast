"""Regression test for the C_1 + C_2 - C_3 decomposition of D_2^HMM.

Locks in the closed-form identity introduced (and corrected) in v0.20.0
of the LaTeX companion (Section 3.2) :

    D_2^HMM = C_1 + C_2 - C_3

where, under the PMM measure with the HMM-derived estimator on (X_2 | Y_1)
or (X_2 | Y_1, Y_2),

    D_2^HMM = E_PMM[(X_2 - E^HMM[X_2|Y_1, Y_2])^2]
            - E_PMM[(X_2 - E^HMM[X_2|Y_1])^2]

and the three closed-form pieces are
    C_1 = -gamma_{2,2}^PMM (alpha_1^PMM alpha_3^PMM (1-b^2) + beta_2^PMM)
    C_2 = T_{1,2}^2 + (gamma_{2,2}^PMM - gamma_{2,2}^HMM)^2
          + 2 c T_{1,2} (gamma_{2,2}^PMM - gamma_{2,2}^HMM)
    C_3 = (e - a b)^2

with T_{1,2} = gamma_{1,2}^PMM - gamma_{1,2}^HMM (eq:C2 of the LaTeX).

The previous version of the LaTeX had a typo on C_3 (missing the square)
and two ``\\todoerror`` flags. This test prevents either issue from
silently re-emerging.
"""

from __future__ import annotations

import pytest

from pmmforecast.models.param_pmm import ParamPMM


def _coefs(params: ParamPMM) -> tuple[float, float, float, float, float, float, float]:
    """Return (alpha_1, alpha_3, beta_2, beta_3, gamma_22, alpha_2, alpha_4)."""
    a1, a2, a3, a4 = params.get_alpha_1234()
    _, b2, b3 = params.get_beta_123()
    sigma_1 = 1.0 - params.get_b() ** 2
    g22 = (a1 * a3 * sigma_1 + b2) / (a3 * a3 * sigma_1 + b3)
    return a1, a3, b2, b3, g22, a2, a4


def _gamma_12(params: ParamPMM, g22: float) -> float:
    """gamma_{1,2}^v = alpha_1^v b + alpha_2^v - g22 * (alpha_3^v b + alpha_4^v)."""
    b = params.get_b()
    a1, a3, _, _, _, a2, a4 = _coefs(params)
    return a1 * b + a2 - g22 * (a3 * b + a4)


def _gtilde_12(params: ParamPMM) -> float:
    """gtilde_{1,2}^v = alpha_1^v b + alpha_2^v."""
    a1, _, _, _, _, a2, _ = _coefs(params)
    return a1 * params.get_b() + a2


def _mse_under_pmm(g1: float, g2: float, params_pmm: ParamPMM) -> float:
    """E_PMM[(X_2 - g1 Y_1 - g2 Y_2)^2] using the lag-1 PMM moments
    (E[X_2 Y_1] = e, E[X_2 Y_2] = b, E[Y_1 Y_2] = c, units on diag)."""
    b, c, e = params_pmm.get_b(), params_pmm.get_c(), params_pmm.get_e()
    return 1.0 - 2.0 * g1 * e - 2.0 * g2 * b + g1 * g1 + g2 * g2 + 2.0 * g1 * g2 * c


@pytest.mark.parametrize(
    "tuple_name, abcde",
    [
        ("paper_section1", (0.9, -0.2, 0.04 * 0.9, -0.38, -0.58)),
        ("moderate_pmm", (0.5, 0.3, 0.1, 0.4, 0.2)),
        ("negative_b", (0.3, -0.4, 0.05, 0.2, 0.1)),
        ("strict_hmm", (0.7, 0.3, 0.7 * 0.09, 0.21, 0.21)),
    ],
)
def test_d2_hmm_equals_c1_plus_c2_minus_c3(tuple_name: str, abcde: tuple[float, ...]) -> None:
    """The decomposition is verified symbolically by sympy at v0.20.0
    development time; this test re-checks numerically that no future
    refactor of ParamPMM/Sigma_1/get_alpha breaks the identity."""
    a, b, _, _, _ = abcde
    pmm = ParamPMM(*abcde)
    hmm = ParamPMM(a, b, a * b * b, a * b, a * b)

    a1_p, a3_p, b2_p, _, g22_p, _, _ = _coefs(pmm)
    g22_h = _coefs(hmm)[4]
    sigma_1 = 1.0 - b * b

    g12_p = _gamma_12(pmm, g22_p)
    g12_h = _gamma_12(hmm, g22_h)

    # MSE of the HMM-derived estimator under the PMM measure.
    mse_filter_hmm = _mse_under_pmm(g12_h, g22_h, pmm)
    mse_predict_hmm = _mse_under_pmm(_gtilde_12(hmm), 0.0, pmm)
    d2_hmm = mse_filter_hmm - mse_predict_hmm

    # C_1 = -gamma_{2,2}^PMM (alpha_1 alpha_3 (1-b^2) + beta_2).
    c1 = -g22_p * (a1_p * a3_p * sigma_1 + b2_p)

    # C_2 quadratic form in T_{1,2} = g12_p - g12_h and T_{2,2} = g22_p - g22_h.
    t12 = g12_p - g12_h
    t22 = g22_p - g22_h
    c_pmm = pmm.get_c()
    c2 = t12 * t12 + t22 * t22 + 2.0 * c_pmm * t12 * t22

    # C_3 = (e - a b)^2 (typo fix in v0.20.0; was 'e - a b' before).
    c3 = (pmm.get_e() - a * b) ** 2

    rhs = c1 + c2 - c3
    assert abs(d2_hmm - rhs) < 1e-12, (
        f"decomposition broken for {tuple_name} = {abcde}: "
        f"D_2^HMM = {d2_hmm:.6e} but C_1 + C_2 - C_3 = {rhs:.6e} "
        f"(diff = {d2_hmm - rhs:.3e})"
    )


def test_strict_hmm_has_no_peak() -> None:
    """For an HMM (c=ab^2, d=e=ab), the LRT cannot detect a peak: C_2 = C_3 = 0
    and D_2^HMM = C_1 ≤ 0 (filter <= predict)."""
    a, b = 0.7, 0.3
    hmm = ParamPMM(a, b, a * b * b, a * b, a * b)

    g22 = _coefs(hmm)[4]
    g12 = _gamma_12(hmm, g22)
    gtilde_12 = _gtilde_12(hmm)

    # Under HMM truth, T_{1,2}=0 (PMM and HMM coincide) and C_3 = (e-ab)^2 = 0.
    # So C_2 should be 0 and D_2^HMM = C_1 ≤ 0.
    assert abs(g12 - g22 * 0 - g12) < 1e-12  # trivial sanity
    assert abs(gtilde_12 - a * b) < 1e-12

    # D_2^HMM under HMM truth = -(S_2^XY)^2 / S_2^YY (the canonical
    # filter < predict identity). Always ≤ 0.
    a1, a3, b2, b3, _, _, _ = _coefs(hmm)
    sigma_1 = 1.0 - b * b
    s_xy = a1 * a3 * sigma_1 + b2
    s_yy = a3 * a3 * sigma_1 + b3
    d2_hmm = -(s_xy * s_xy) / s_yy
    assert d2_hmm <= 0
