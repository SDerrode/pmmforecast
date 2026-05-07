"""Tests for prg.classes.reference_models."""

from __future__ import annotations

import pytest

from prg.classes.param_pmm import ParamPMM
from prg.classes.reference_models import (
    REFERENCE_MODELS,
    ReferenceModel,
    get_reference_model,
)


class TestReferenceModelDataclass:
    def test_to_param_pmm_returns_paramtype(self) -> None:
        model = REFERENCE_MODELS["moderate_pmm"]
        pmm = model.to_param_pmm()
        assert isinstance(pmm, ParamPMM)
        assert pmm.get_abcde() == model.tuple

    def test_frozen(self) -> None:
        """The dataclass is frozen so callers can't mutate a registered model."""
        from dataclasses import FrozenInstanceError

        model = REFERENCE_MODELS["showcase"]
        with pytest.raises(FrozenInstanceError):
            model.name = "mutated"  # type: ignore[misc]


class TestReferenceModelsRegistry:
    def test_all_models_are_constructible(self) -> None:
        """Every registered tuple must build a valid ParamPMM. This is the
        cardinal invariant of the registry — a regression here would
        silently break every parametrised test that depends on the
        ``reference_pmm`` fixture."""
        for name, model in REFERENCE_MODELS.items():
            try:
                pmm = model.to_param_pmm()
            except Exception as exc:
                pytest.fail(f"reference model {name!r} no longer builds: {exc}")
            assert isinstance(pmm, ParamPMM)

    def test_each_model_has_nonempty_rationale(self) -> None:
        """The rationale field is the test-id seen by pytest; an empty
        rationale would degrade triagability of failures."""
        for model in REFERENCE_MODELS.values():
            assert len(model.rationale) > 20, (
                f"rationale for {model.name!r} is too short: {model.rationale!r}"
            )

    def test_names_are_unique(self) -> None:
        names = [m.name for m in REFERENCE_MODELS.values()]
        assert len(names) == len(set(names))

    def test_strict_hmm_is_actually_hmm(self) -> None:
        """The ``strict_hmm`` reference must satisfy the HMM constraint."""
        hmm = REFERENCE_MODELS["strict_hmm"].to_param_pmm()
        assert hmm.is_hmm()


class TestGetReferenceModel:
    def test_known_name(self) -> None:
        model = get_reference_model("showcase")
        assert isinstance(model, ReferenceModel)
        assert model.name == "showcase"

    def test_unknown_name_raises_with_valid_list(self) -> None:
        with pytest.raises(KeyError, match="Unknown reference model"):
            get_reference_model("does_not_exist")

    def test_unknown_name_lists_valid_names(self) -> None:
        try:
            get_reference_model("nope")
        except KeyError as exc:
            # Error message embeds the comma-separated list of valid names.
            for name in REFERENCE_MODELS:
                assert name in str(exc)
