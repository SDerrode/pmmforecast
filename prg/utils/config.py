"""TOML session configuration for pmmforecast.

A *session* file is a single TOML document that captures everything needed
to reproduce one Monte-Carlo run: which model, how many samples, where the
prediction starts, where the artefacts go, and so on. The CLIs accept it
through ``--config session.toml``; values from the file populate argparse
defaults and any explicit CLI flag overrides them.

Schema (sections may be omitted; their ``__init__`` defaults apply)::

    [model]
    a = 0.5454545454545454
    b = 0.2727272727272727
    c = 0.09090909090909091
    d = 0.9090909090909092
    e = 0.9090909090909092

    [simulation]
    n_samples = 200
    n_exp = 1
    seed = 0xdeadbeef          # optional; one int per simulator

    [predictor]
    start_predict_index = 80

    [theoretical]
    grid_samples = 0
    predict_threshold = 0.01

    [output]
    repobase = "./data"
    plot = false
    with_2sigma = false
    log_file = "logs/run.log"  # optional
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover — exercised on py3.10 only
    import tomli as tomllib

import tomli_w

from prg.utils.exceptions import ConfigError


@dataclass
class ModelConfig:
    """Five-tuple ``(a, b, c, d, e)`` defining a 1D PMM."""

    a: float = 0.5454545454545454
    b: float = 0.2727272727272727
    c: float = 0.09090909090909091
    d: float = 0.9090909090909092
    e: float = 0.9090909090909092

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return self.a, self.b, self.c, self.d, self.e


@dataclass
class SimulationConfig:
    n_samples: int = 100
    n_exp: int = 1
    seed: int | None = None


@dataclass
class PredictorConfig:
    start_predict_index: int = 10


@dataclass
class TheoreticalConfig:
    grid_samples: int = 0
    predict_threshold: float = 0.01


@dataclass
class OutputConfig:
    repobase: str = "./data"
    plot: bool = False
    with_2sigma: bool = False
    log_file: str | None = None


@dataclass
class SessionConfig:
    """Top-level session: a model + run knobs + output knobs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    theoretical: TheoreticalConfig = field(default_factory=TheoreticalConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


_SECTION_TO_DC: dict[str, type] = {
    "model": ModelConfig,
    "simulation": SimulationConfig,
    "predictor": PredictorConfig,
    "theoretical": TheoreticalConfig,
    "output": OutputConfig,
}


def _coerce_section(name: str, payload: dict[str, Any], dc_type: type) -> Any:
    """Build a dataclass instance from a TOML section dict.

    Unknown keys raise :class:`ConfigError`; missing keys fall back to the
    dataclass defaults.
    """
    valid_names = {f.name for f in fields(dc_type)}
    unknown = set(payload) - valid_names
    if unknown:
        raise ConfigError(
            f"section [{name}] contains unknown key(s): "
            f"{sorted(unknown)} (allowed: {sorted(valid_names)})"
        )
    return dc_type(**payload)


def load_session(path: str | Path) -> SessionConfig:
    """Load a session config from a TOML file.

    Raises :class:`ConfigError` on parse errors, missing files, or unknown
    sections / keys.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"session config not found: {file_path}")
    try:
        with file_path.open("rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"failed to parse {file_path}: {exc}") from exc

    unknown_sections = set(raw) - set(_SECTION_TO_DC)
    if unknown_sections:
        raise ConfigError(
            f"unknown section(s) in {file_path}: {sorted(unknown_sections)} "
            f"(allowed: {sorted(_SECTION_TO_DC)})"
        )

    section_kwargs = {
        name: _coerce_section(name, raw.get(name, {}), dc_type)
        for name, dc_type in _SECTION_TO_DC.items()
    }
    return SessionConfig(**section_kwargs)


def save_session(session: SessionConfig, path: str | Path) -> Path:
    """Serialise a session config to a TOML file (overwriting if present)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        section: _to_serialisable(getattr(session, section))
        for section in _SECTION_TO_DC
    }
    with file_path.open("wb") as f:
        tomli_w.dump(payload, f)
    return file_path


def _to_serialisable(obj: Any) -> Any:
    """Convert a dataclass tree to a tomli-w-friendly dict (dropping ``None``).

    ``None`` values are removed because TOML has no null literal.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: v for k, v in asdict(obj).items() if v is not None}
    return obj


def apply_cli_overrides(session: SessionConfig, **overrides: Any) -> None:
    """Apply non-None CLI overrides on top of a session config *in place*.

    The ``overrides`` mapping uses dotted keys, e.g. ``"simulation.n_samples"``.
    A ``None`` override means the CLI flag was not supplied, in which case
    the session value wins. Renamed in v0.11.0 (was ``merge_cli_overrides``,
    which both mutated and returned). The legacy name is preserved as an
    alias for backwards compatibility.
    """
    for dotted, value in overrides.items():
        if value is None:
            continue
        section, _, key = dotted.partition(".")
        if not key or section not in _SECTION_TO_DC:
            raise ConfigError(
                f"unknown override path: {dotted!r} "
                f"(expected 'section.key' where section in {sorted(_SECTION_TO_DC)})"
            )
        target = getattr(session, section)
        if not hasattr(target, key):
            raise ConfigError(
                f"override path {dotted!r} targets unknown key {key!r} on "
                f"{type(target).__name__}"
            )
        setattr(target, key, value)


def merge_cli_overrides(session: SessionConfig, **overrides: Any) -> SessionConfig:
    """Deprecated alias for :func:`apply_cli_overrides` that also returns
    the (mutated) session. Kept for backwards compatibility through the
    v0.11.x cycle; new code should call :func:`apply_cli_overrides`."""
    apply_cli_overrides(session, **overrides)
    return session
