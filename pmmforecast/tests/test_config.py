"""Tests for pmmforecast.utils.config (TOML session helpers)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pmmforecast.utils.config import (
    ModelConfig,
    OutputConfig,
    PredictorConfig,
    SessionConfig,
    SimulationConfig,
    TheoreticalConfig,
    load_session,
    merge_cli_overrides,
    save_session,
)
from pmmforecast.utils.exceptions import ConfigError


class TestSessionRoundTrip:
    def test_default_session_roundtrip(self, tmp_path: Path) -> None:
        original = SessionConfig()
        path = save_session(original, tmp_path / "default.toml")
        assert path.is_file()
        loaded = load_session(path)
        assert loaded.model.as_tuple() == original.model.as_tuple()
        assert loaded.simulation.n_samples == original.simulation.n_samples
        assert loaded.predictor.start_predict_index == original.predictor.start_predict_index

    def test_partial_session_uses_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "minimal.toml"
        path.write_text("[model]\na = 0.3\nb = 0.1\nc = 0.0\nd = 0.05\ne = 0.05\n")
        loaded = load_session(path)
        assert loaded.model.a == 0.3
        # Sections omitted from the file fall back to dataclass defaults.
        assert loaded.simulation.n_samples == SimulationConfig().n_samples
        assert loaded.predictor.start_predict_index == PredictorConfig().start_predict_index

    def test_seed_optional(self, tmp_path: Path) -> None:
        # ``seed`` is None by default; saving must drop it (TOML has no null).
        path = save_session(SessionConfig(), tmp_path / "with_none.toml")
        text = path.read_text()
        assert "seed" not in text
        # And loading still works.
        loaded = load_session(path)
        assert loaded.simulation.seed is None

    def test_seed_persists_when_set(self, tmp_path: Path) -> None:
        s = SessionConfig(simulation=SimulationConfig(seed=12345))
        path = save_session(s, tmp_path / "with_seed.toml")
        loaded = load_session(path)
        assert loaded.simulation.seed == 12345


class TestErrors:
    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_session(tmp_path / "does-not-exist.toml")

    def test_unknown_section_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.toml"
        path.write_text("[notasection]\nfoo = 1\n")
        with pytest.raises(ConfigError, match="unknown section"):
            load_session(path)

    def test_unknown_key_in_section_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.toml"
        path.write_text("[model]\nf = 99.0\n")  # 'f' is not a model key
        with pytest.raises(ConfigError, match="unknown key"):
            load_session(path)

    def test_malformed_toml_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.toml"
        path.write_text("[model\nthis is not valid TOML")
        with pytest.raises(ConfigError, match="failed to parse"):
            load_session(path)


class TestMergeCliOverrides:
    def test_none_is_skipped(self) -> None:
        s = SessionConfig()
        merge_cli_overrides(
            s,
            **{"simulation.n_samples": None, "simulation.n_exp": 50},
        )
        # n_samples kept its default; n_exp updated.
        assert s.simulation.n_samples == SimulationConfig().n_samples
        assert s.simulation.n_exp == 50

    def test_unknown_path_raises(self) -> None:
        s = SessionConfig()
        with pytest.raises(ConfigError, match="unknown override"):
            merge_cli_overrides(s, **{"nope.key": 42})

    def test_unknown_key_in_section_raises(self) -> None:
        s = SessionConfig()
        with pytest.raises(ConfigError, match="unknown key"):
            merge_cli_overrides(s, **{"simulation.bogus": 1})


class TestModelConfig:
    def test_as_tuple(self) -> None:
        m = ModelConfig(a=0.1, b=0.2, c=0.3, d=0.4, e=0.5)
        assert m.as_tuple() == (0.1, 0.2, 0.3, 0.4, 0.5)


class TestSessionAccessors:
    def test_default_section_types(self) -> None:
        s = SessionConfig()
        assert isinstance(s.model, ModelConfig)
        assert isinstance(s.simulation, SimulationConfig)
        assert isinstance(s.predictor, PredictorConfig)
        assert isinstance(s.theoretical, TheoreticalConfig)
        assert isinstance(s.output, OutputConfig)
