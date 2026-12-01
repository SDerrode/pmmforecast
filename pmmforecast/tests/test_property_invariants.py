"""Hypothesis-based property tests on the PMM algebraic invariants.

These tests draw random ``(a, b, c, d, e)`` tuples in ``[-0.95, 0.95]^5``
and verify mathematical invariants that must hold for *every*
constructible PMM. Many tuples in that box fall outside the PD region
of Γ_PMM and are filtered out via :func:`hypothesis.assume` — the
remaining 30-50 % give us a much wider coverage of the parameter
space than the five hand-picked reference tuples.

Properties verified
-------------------
- Constructibility ⇒ ``BBᵀ`` and ``Γ`` are PD (their eigenvalues are
  all strictly positive within ``1e-10`` numerical slack).
- ``B Bᵀ == BBᵀ`` to machine precision (Cholesky factorisation
  invariant — exercised by *every* simulator call).
- ``A Q₁ == Q₂`` (definition of ``A = Q₂ Q₁⁻¹``).
- HMM closure: ``ParamPMM(a, b, ab², ab, ab)`` always satisfies
  ``is_hmm()`` and has rank-1 ``A``.
- Filter recursion yields finite, non-negative variance for any
  constructible PMM.
- Y-only NLL is invariant under the sign flip ``(b, d, e) → -(b, d, e)``
  whenever both flipped and unflipped tuples are constructible — one
  member of the wider equivalence class (same ``(c, tr A, det A)``) that
  motivates the ``b ≥ 0`` post-processing in :func:`estimate_pmm_mle_y_only`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from pmmforecast.inference.estimation import neg_log_likelihood_y_only
from pmmforecast.inference.pmm_filter import PMMFilter1D
from pmmforecast.models.param_pmm import ParamPMM, check_th_pmm_hmm
from pmmforecast.models.pmm_simulator import PMMSimulator1D
from pmmforecast.utils.exceptions import NumericError, ParamPMMError

# A wider box than (-1, 1) would put many candidates literally on the
# algebraic boundary (b = ±1, c = ±1) which the constructor rejects
# unconditionally. Restricting to [-0.95, 0.95] keeps shrinking useful
# without losing the diversity of the interior.
_PARAM = st.floats(
    min_value=-0.95,
    max_value=0.95,
    allow_nan=False,
    allow_infinity=False,
)


@st.composite
def _pmm_tuples(draw) -> tuple[float, float, float, float, float]:
    """Five independent draws in ``[-0.95, 0.95]``."""
    return (
        draw(_PARAM),
        draw(_PARAM),
        draw(_PARAM),
        draw(_PARAM),
        draw(_PARAM),
    )


def _try_construct(tup: tuple[float, ...]) -> ParamPMM | None:
    """Attempt to build a PMM ; return ``None`` on PD rejection.

    Pair with ``assume(p is not None); assert p is not None`` at the
    call site — the ``assume`` rejects the example for Hypothesis, the
    ``assert`` narrows the type for mypy.
    """
    try:
        return ParamPMM(*tup)
    except ParamPMMError:
        return None


# Common settings: more examples on the cheap tests, fewer on the
# expensive ones (filter / NLL evaluations). ``deadline=None`` because
# the constructor's full PD pipeline can take ~50ms on the slowest CI
# runners and Hypothesis's default 200ms gets flaky.
_FAST = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_MEDIUM = settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_SLOW = settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# ---------------------------------------------------------------------------
# Algebraic invariants of a constructed PMM
# ---------------------------------------------------------------------------


class TestConstructibilityInvariants:
    @given(tup=_pmm_tuples())
    @_FAST
    def test_bbt_is_pd(self, tup: tuple[float, ...]) -> None:
        """If construction succeeds, BBᵀ has all positive eigenvalues."""
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        eigs = np.linalg.eigvalsh(params.get_bbt())
        assert float(eigs.min()) > -1e-12, f"BBᵀ has non-positive eigenvalue for {tup}: eigs={eigs}"

    @given(tup=_pmm_tuples())
    @_FAST
    def test_gamma_is_pd(self, tup: tuple[float, ...]) -> None:
        """If construction succeeds, the 4×4 Γ_PMM is PD."""
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        eigs = np.linalg.eigvalsh(params.get_gamma())
        assert float(eigs.min()) > -1e-12, f"Γ has non-positive eigenvalue for {tup}: eigs={eigs}"

    @given(tup=_pmm_tuples())
    @_FAST
    def test_b_satisfies_cholesky_identity(self, tup: tuple[float, ...]) -> None:
        """``B Bᵀ`` must equal ``BBᵀ`` to machine precision (Cholesky)."""
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        b = params.get_b_matrix()
        bbt = params.get_bbt()
        max_diff = float(np.max(np.abs(b @ b.T - bbt)))
        assert max_diff < 1e-10, f"||B Bᵀ - BBᵀ|| = {max_diff:.3e} for {tup}"

    @given(tup=_pmm_tuples())
    @_FAST
    def test_a_q1_eq_q2(self, tup: tuple[float, ...]) -> None:
        """``A Q₁ == Q₂`` by definition of ``A = Q₂ Q₁⁻¹``."""
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        a_mat = params.get_a_matrix()
        q1 = params.get_q1()
        q2 = params.get_q2()
        max_diff = float(np.max(np.abs(a_mat @ q1 - q2)))
        assert max_diff < 1e-9, f"||A Q₁ - Q₂|| = {max_diff:.3e} for {tup}"


# ---------------------------------------------------------------------------
# HMM closure
# ---------------------------------------------------------------------------


class TestHmmClosure:
    @given(a=_PARAM, b=_PARAM)
    @_FAST
    def test_hmm_tuple_detected(self, a: float, b: float) -> None:
        """``ParamPMM(a, b, ab², ab, ab).is_hmm()`` is always True."""
        tup = (a, b, a * b * b, a * b, a * b)
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        assert params.is_hmm(), f"is_hmm() returned False for HMM tuple {tup}"

    @given(a=_PARAM, b=_PARAM)
    @_FAST
    def test_hmm_a_is_rank_one(self, a: float, b: float) -> None:
        """The A matrix of an HMM is rank 1 (second column is zero)."""
        tup = (a, b, a * b * b, a * b, a * b)
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        a_mat = params.get_a_matrix()
        # Second column should be (close to) zero by the HMM constraint.
        max_col2 = float(np.max(np.abs(a_mat[:, 1])))
        assert max_col2 < 1e-10, f"HMM second col of A not zero: {a_mat[:, 1]}"


# ---------------------------------------------------------------------------
# check_th_pmm_hmm consistency
# ---------------------------------------------------------------------------


class TestCheckThPmmHmm:
    @given(tup=_pmm_tuples())
    @_FAST
    def test_returned_pmm_matches_input(self, tup: tuple[float, ...]) -> None:
        """When ``check_th_pmm_hmm`` returns a PMM, its tuple equals the input."""
        pmm, _ = check_th_pmm_hmm(*tup)
        assume(pmm is not None)
        assert pmm is not None  # narrow for mypy
        assert pmm.get_abcde() == tup

    @given(tup=_pmm_tuples())
    @_FAST
    def test_returned_hmm_satisfies_constraint(
        self,
        tup: tuple[float, ...],
    ) -> None:
        """The returned HMM analogue is always a real HMM."""
        _, hmm = check_th_pmm_hmm(*tup)
        assume(hmm is not None)
        assert hmm is not None  # narrow for mypy
        assert hmm.is_hmm()


# ---------------------------------------------------------------------------
# Filter recursion well-posedness
# ---------------------------------------------------------------------------


class TestFilterWellPosed:
    @given(tup=_pmm_tuples())
    @_MEDIUM
    def test_var_filter_finite_and_nonneg(
        self,
        tup: tuple[float, ...],
    ) -> None:
        """Var[X_n | Y_1^n] is finite and non-negative for all n in 1..10."""
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None
        flt = PMMFilter1D(simul_params=None, filter_params=params, n_samples=10)
        try:
            var_gen = flt.var_filter_generator()
            for _ in range(10):
                var_filter, _s_n = next(var_gen)
                assert math.isfinite(var_filter), f"non-finite Var[X_n|Y_1^n] for {tup}: {var_filter}"
                assert var_filter >= -1e-10, f"negative Var[X_n|Y_1^n] for {tup}: {var_filter}"
        except NumericError:
            # The recursion can legitimately diverge for borderline-stable
            # models (rho(A) ~ 1) — these are flagged by warning at
            # construction. Property holds for the well-posed cases only.
            assume(False)


# ---------------------------------------------------------------------------
# Y-only NLL identifiability symmetry
# ---------------------------------------------------------------------------


class TestYOnlyIdentifiability:
    @given(tup=_pmm_tuples())
    @_SLOW
    def test_neg_log_likelihood_invariant_under_sign_flip(
        self,
        tup: tuple[float, ...],
    ) -> None:
        """``NLL_y(a, b, c, d, e) == NLL_y(a, -b, c, -d, -e)`` whenever both
        tuples are constructible — one member of the larger equivalence class
        (same ``(c, tr A, det A)``, see ``TestYOnlyEquivalenceClass`` in
        ``test_estimation.py``) that motivates the ``b >= 0`` convention in
        :func:`estimate_pmm_mle_y_only`."""
        params = _try_construct(tup)
        assume(params is not None)
        assert params is not None

        a, b, c, d, e = tup
        flipped = (a, -b, c, -d, -e)
        assume(_try_construct(flipped) is not None)

        # Generate a Y trajectory under the original PMM.
        sim = PMMSimulator1D(params, n_samples=100)
        sim.set_seed(0)
        try:
            traj = np.array(list(sim.simulate_generator()))
        except NumericError:
            assume(False)
            return
        y_arr = traj[:, 1]
        # Standardise as the estimator would.
        y_std = (y_arr - y_arr.mean()) / y_arr.std(ddof=0)

        nll_pos = neg_log_likelihood_y_only(np.array(tup), y_std)
        nll_neg = neg_log_likelihood_y_only(np.array(flipped), y_std)

        # Both finite ⇒ they must agree.
        if math.isfinite(nll_pos) and math.isfinite(nll_neg):
            # Use a relative tolerance because the magnitudes scale with N.
            tol = 1e-6 * max(abs(nll_pos), 1.0)
            assert abs(nll_pos - nll_neg) < tol, (
                f"NLL not invariant under sign flip for {tup}: "
                f"pos={nll_pos:.6f}, neg={nll_neg:.6f}, diff={abs(nll_pos - nll_neg):.3e}"
            )


# ---------------------------------------------------------------------------
# Constructor strictness on the boundary
# ---------------------------------------------------------------------------


class TestBoundaryRejection:
    @given(b_sign=st.sampled_from([1.0, -1.0]), a=_PARAM, c=_PARAM, d=_PARAM, e=_PARAM)
    @_FAST
    def test_b_pm1_always_rejected(
        self,
        b_sign: float,
        a: float,
        c: float,
        d: float,
        e: float,
    ) -> None:
        """``b = ±1`` is rejected unconditionally (the recursion divides
        by ``1 - b²``)."""
        with pytest.raises(ParamPMMError, match="b must not equal"):
            ParamPMM(a, b_sign, c, d, e)

    @given(c_sign=st.sampled_from([1.0, -1.0]), a=_PARAM, b=_PARAM, d=_PARAM, e=_PARAM)
    @_FAST
    def test_c_pm1_always_rejected(
        self,
        c_sign: float,
        a: float,
        b: float,
        d: float,
        e: float,
    ) -> None:
        """``c = ±1`` is rejected (would force ``alpha_3 = beta_3 = 0``)."""
        with pytest.raises(ParamPMMError, match="c must not equal"):
            ParamPMM(a, b, c_sign, d, e)
