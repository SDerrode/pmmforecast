"""Tests for the pmmforecast.utils.exceptions hierarchy."""

from __future__ import annotations

import pytest

from pmmforecast.utils.exceptions import (
    ConfigError,
    ConvergenceError,
    NumericError,
    ParamPMMError,
    PMMError,
)


class TestHierarchy:
    @pytest.mark.parametrize(
        "cls",
        [ParamPMMError, NumericError, ConvergenceError, ConfigError],
    )
    def test_subclass_of_pmmerror(self, cls: type) -> None:
        assert issubclass(cls, PMMError)

    def test_param_pmm_error_is_value_error(self) -> None:
        assert issubclass(ParamPMMError, ValueError)

    def test_numeric_error_is_floating_point_error(self) -> None:
        assert issubclass(NumericError, FloatingPointError)

    def test_convergence_error_is_runtime_error(self) -> None:
        assert issubclass(ConvergenceError, RuntimeError)

    def test_config_error_is_value_error(self) -> None:
        assert issubclass(ConfigError, ValueError)


class TestRaiseAndCatch:
    def test_can_catch_via_pmmerror_base(self) -> None:
        with pytest.raises(PMMError):
            raise ParamPMMError("oops")

    def test_can_catch_via_value_error(self) -> None:
        with pytest.raises(ValueError):
            raise ParamPMMError("oops")
