"""Canonical PMM reference models.

A small zoo of constructible ``(a, b, c, d, e)`` tuples used as fixed
reference points by the test suite, the tutorials and the LaTeX
companion. Each tuple ships with a short ``rationale`` explaining
*why* it is interesting (which paper section it belongs to, what
algebraic / numerical regime it exercises, etc.).

The reference set is deliberately small (5 tuples) and was chosen to
span : (i) the canonical "showcase" tuple used everywhere in the
README and tutorials, (ii) the two paper-section-1 models, (iii)
the strict HMM subset, (iv) a generic well-conditioned PMM, (v) a
PMM in the ``b < 0`` quadrant.

Tuples on the algebraic boundary (``det(BBt) = 0`` or
``det(Gamma) = 0``) cannot be added here because the strict
:class:`~pmmforecast.models.param_pmm.ParamPMM` constructor rejects them.
They are exercised through ``tutorial_06_algebraic_boundaries``
instead.

To add a new reference model:

1. Append a :class:`ReferenceModel` instance to the bottom of this
   module's ``REFERENCE_MODELS`` dict.
2. Make sure ``ParamPMM(*model.tuple)`` constructs without raising.
3. Set the ``rationale`` field clearly — it is shown to the user as
   the pytest test id and the failure message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from pmmforecast.models.param_pmm import ParamPMM


@dataclass(frozen=True)
class ReferenceModel:
    """A named (a, b, c, d, e) tuple with a documented rationale.

    Attributes
    ----------
    name
        Short identifier, used as the pytest parameter id.
    tuple
        The five-parameter tuple. Must be constructible by
        :class:`ParamPMM` without raising.
    rationale
        One-line explanation of why this tuple is interesting,
        typically referencing the paper or the LaTeX companion.
    """

    name: str
    tuple: tuple[float, float, float, float, float]
    rationale: str

    def to_param_pmm(self) -> ParamPMM:
        """Materialise the tuple into a :class:`ParamPMM` instance."""
        return ParamPMM(*self.tuple)


_SHOWCASE: Final = ReferenceModel(
    name="showcase",
    tuple=(6 / 11, 3 / 11, 1 / 11, 10 / 11, 10 / 11),
    rationale=(
        "Canonical headline tuple used throughout the README and tutorials. "
        "Borderline conditioning: rho(A) ~ 0.995, det(BBt) ~ 2.6e-3."
    ),
)

_PAPER_SECTION1: Final = ReferenceModel(
    name="paper_section1",
    tuple=(0.9, -0.2, 0.04 * 0.9, 0.9 * -0.2 - 0.2, 0.9 * -0.2 - 0.4),
    rationale=(
        "Second model of paper Section 1: a=0.9, b=-0.2, c=ab^2, d=ab-0.2, "
        "e=ab-0.4. Reproduced as the headline of tutorial_00."
    ),
)

_STRICT_HMM: Final = ReferenceModel(
    name="strict_hmm",
    tuple=(0.7, 0.3, 0.7 * 0.09, 0.21, 0.21),
    rationale=("An HMM in PMM clothing (c=ab^2, d=e=ab); rank-1 A. Used as the HMM null in tutorial_08."),
)

_MODERATE_PMM: Final = ReferenceModel(
    name="moderate_pmm",
    tuple=(0.5, 0.3, 0.1, 0.4, 0.2),
    rationale=(
        "Well-conditioned generic PMM (rho(A) ~ 0.52, det(BBt) ~ 0.62). "
        "Default choice for estimation tests where the showcase's slow "
        "mixing would inflate Monte-Carlo error bars."
    ),
)

_NEGATIVE_B: Final = ReferenceModel(
    name="negative_b",
    tuple=(0.3, -0.4, 0.05, 0.2, 0.1),
    rationale=(
        "Asymmetric PMM in the b<0 quadrant (rho(A) ~ 0.57, det(BBt) ~ 0.56). "
        "Covers the negative-correlation case in regression tests."
    ),
)


REFERENCE_MODELS: Final[dict[str, ReferenceModel]] = {
    model.name: model for model in (_SHOWCASE, _PAPER_SECTION1, _STRICT_HMM, _MODERATE_PMM, _NEGATIVE_B)
}


def get_reference_model(name: str) -> ReferenceModel:
    """Look up a reference model by name.

    Raises
    ------
    KeyError
        If ``name`` is not one of the registered reference models.
        The error message lists the valid names.
    """
    if name not in REFERENCE_MODELS:
        valid = ", ".join(sorted(REFERENCE_MODELS))
        raise KeyError(f"Unknown reference model {name!r}; valid: {valid}")
    return REFERENCE_MODELS[name]
