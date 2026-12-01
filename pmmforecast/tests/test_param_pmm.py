"""Tests for pmmforecast.models.param_pmm."""

from __future__ import annotations

import numpy as np
import pytest

from pmmforecast.models.param_pmm import (
    ParamPMM,
    ParamPMMGenerator,
    check_cov_matrix,
    check_th_pmm_hmm,
)
from pmmforecast.utils.exceptions import ParamPMMError


class TestCheckCovMatrix:
    def test_identity_is_valid(self) -> None:
        assert check_cov_matrix(np.eye(3)) is True

    def test_negative_definite_is_invalid(self) -> None:
        assert check_cov_matrix(-np.eye(2)) is False

    def test_singular_is_invalid(self) -> None:
        assert check_cov_matrix(np.array([[1.0, 1.0], [1.0, 1.0]])) is False


class TestParamPMMConstruction:
    @pytest.mark.parametrize("b", [1.0, -1.0])
    def test_b_pm1_raises(self, b: float) -> None:
        with pytest.raises(ParamPMMError, match="b must not equal"):
            ParamPMM(0.5, b, 0.1, 0.2, 0.2)

    @pytest.mark.parametrize("c", [1.0, -1.0])
    def test_c_pm1_raises(self, c: float) -> None:
        with pytest.raises(ParamPMMError, match="c must not equal"):
            ParamPMM(0.5, 0.3, c, 0.2, 0.2)

    def test_non_pd_gamma_raises(self) -> None:
        # All-1 quintet → Gamma is singular and far from PD.
        with pytest.raises(ParamPMMError):
            ParamPMM(0.99, 0.99, 0.99, 0.99, 0.5)

    def test_known_valid_tuple(self, pmm_params: ParamPMM) -> None:
        assert pmm_params.is_valid() is True
        assert pmm_params.get_a_matrix().shape == (2, 2)
        assert pmm_params.get_bbt().shape == (2, 2)
        assert pmm_params.get_b_matrix().shape == (2, 2)

    def test_bbt_is_symmetric(self, pmm_params: ParamPMM) -> None:
        bbt = pmm_params.get_bbt()
        np.testing.assert_allclose(bbt, bbt.T, atol=1e-12)

    def test_bbt_is_positive_definite(self, pmm_params: ParamPMM) -> None:
        eigvals = np.linalg.eigvalsh(pmm_params.get_bbt())
        assert np.all(eigvals > 0)

    def test_alpha_beta_match_a_bbt(self, pmm_params: ParamPMM) -> None:
        a_matrix = pmm_params.get_a_matrix()
        bbt = pmm_params.get_bbt()
        assert pmm_params.get_alpha_1() == a_matrix[0, 0]
        assert pmm_params.get_alpha_2() == a_matrix[0, 1]
        assert pmm_params.get_alpha_3() == a_matrix[1, 0]
        assert pmm_params.get_alpha_4() == a_matrix[1, 1]
        assert pmm_params.get_beta_1() == bbt[0, 0]
        assert pmm_params.get_beta_2() == bbt[0, 1]
        assert pmm_params.get_beta_3() == bbt[1, 1]


class TestHMMDetection:
    def test_hmm_tuple_is_detected(self) -> None:
        a, b = 0.7, 0.3
        hmm = ParamPMM(a, b, a * b * b, a * b, a * b)
        assert hmm.is_hmm() is True

    def test_pmm_tuple_is_not_hmm(self, pmm_params: ParamPMM) -> None:
        assert pmm_params.is_hmm() is False


class TestCheckThPmmHmm:
    def test_returns_pair_for_valid_tuple(self, valid_pmm_tuple) -> None:
        pmm, hmm = check_th_pmm_hmm(*valid_pmm_tuple)
        assert pmm is not None
        assert hmm is not None
        assert hmm.is_hmm() is True

    def test_returns_none_for_b_pm1(self) -> None:
        pmm, hmm = check_th_pmm_hmm(0.5, 1.0, 0.1, 0.2, 0.2)
        assert pmm is None and hmm is None


class TestPowerA:
    def test_power_a_generator_yields_consecutive_powers(self, pmm_params: ParamPMM) -> None:
        a_matrix = pmm_params.get_a_matrix()
        gen = pmm_params.power_a_generator(3)
        np.testing.assert_allclose(next(gen), a_matrix)
        np.testing.assert_allclose(next(gen), a_matrix @ a_matrix)
        np.testing.assert_allclose(next(gen), a_matrix @ a_matrix @ a_matrix)


class TestParamPMMGenerator:
    def test_generator_with_param_yields_one(self, valid_pmm_tuple) -> None:
        gen = ParamPMMGenerator(param=valid_pmm_tuple)
        models = list(gen.iter_params())
        assert len(models) == 1
        assert models[0].is_valid()
        assert gen.get_n_models() == 1

    def test_generator_with_preset_yields_one(self) -> None:
        gen = ParamPMMGenerator(param_set_number=0)
        models = list(gen.iter_params())
        assert len(models) == 1

    def test_generator_with_unknown_preset_raises(self) -> None:
        gen = ParamPMMGenerator(param_set_number=99)
        with pytest.raises(KeyError):
            list(gen.iter_params())
