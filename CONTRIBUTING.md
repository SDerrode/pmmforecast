# Contributing to pmmforecast

Thank you for your interest in `pmmforecast`. This document covers the
development setup, the tests, the numerical-rigour norms the codebase
follows, how CI and releases run, and how to report an issue.

## Development install

```bash
git clone https://github.com/SDerrode/pmmforecast.git
cd pmmforecast
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all,docs]"
```

`[all]` pulls in the test tooling (pytest, ruff, mypy, Hypothesis, nbval),
`statsmodels` for the benchmark of tutorial 12 and PyQt6 for the GUI;
`[docs]` adds MkDocs, Material and mkdocstrings for the API reference.

Activate the virtual environment before running the notebooks: the Jupyter
kernel they use runs the first `python` found on the `PATH`.

## Running the checks

```bash
# Test suite (332 tests, a few minutes), including the reproduction of the
# paper's Table 1; `-m "not slow"` skips that one.
pytest

# The 13 tutorials, executed end to end.
pytest --nbval-lax --current-env notebooks/

# Lint, formatting and type checking.
ruff check pmmforecast
ruff format --check pmmforecast
mypy

# The API documentation site, in strict mode (any warning fails).
mkdocs build --strict
```

On a headless machine, set `QT_QPA_PLATFORM=offscreen` so the PyQt6 tests do
not need a display; CI sets the same variable.

## Numerical-rigour norms

This is a numerical library whose correctness is established by comparison
against independent references, not by inspection. Contributions are
expected to follow the same discipline as the existing tests:

- **Compare against an independent oracle.** The filter is checked against
  exact Gaussian conditioning on the whole trajectory, the Y-only likelihood
  against the closed-form AR(1) likelihood when $(d - bc)(e - bc) = 0$, the
  `O(n)` excess MSE against the paper-faithful equations (18)–(24), the
  theoretical MSE against Monte-Carlo estimates, and the filter against the
  independent pairwise Kalman filter of
  [awesomePKF](https://github.com/SDerrode/awesomepkf).
- **Every tolerance is justified by a measured error**, never picked to make
  a test pass. The test's docstring or a comment records what was measured
  and against what.
- **Deterministic seeds only.** Every Monte-Carlo test seeds its generator
  with an integer literal, so a failure can be reproduced exactly.
- **Results do not change silently.** A change that moves a numerical result
  (a fitted tuple, a likelihood, an MSE) says so in `CHANGELOG.md`, with the
  reason.

If you change a numerical routine, run the relevant tests locally and
re-measure the discrepancy rather than widening a tolerance until green.

## Continuous integration

CI is defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and
runs on GitHub on every push and pull request:

- `lint` — `ruff check pmmforecast`;
- `typecheck` — `mypy`;
- `test` — the test suite and the 13 notebooks, on Python 3.10, 3.11 and
  3.12 (the coverage report is uploaded from the 3.12 run);
- `docs` — a strict build of the API documentation site, so a broken
  docstring reference or a dead link fails CI instead of reaching a release;
- `build` — the sdist and the wheel.

Dependabot proposes weekly updates of the Python dependencies and of the
GitHub Actions used by the workflows.

## Releases

1. Bump the version in `pyproject.toml`, `pmmforecast/__init__.py` and
   `CITATION.cff` (and its `date-released`).
2. Move the `[Unreleased]` entries of `CHANGELOG.md` to a new `[X.Y.Z]`
   section.
3. Tag the release commit `vX.Y.Z` and push the tag.
4. Publish a GitHub Release for that tag. Publishing it triggers
   [`publish.yml`](.github/workflows/publish.yml), which checks that the tag
   matches `pmmforecast.__version__` and uploads to PyPI (Trusted Publishing,
   no stored token), and [`pages.yml`](.github/workflows/pages.yml), which
   deploys the API reference to <https://sderrode.github.io/pmmforecast/>.
   Zenodo archives the release and mints its DOI.

A manual run of `publish.yml` from the Actions tab uploads to TestPyPI by
default, as a dry run.

## Reporting an issue

Please use the
[GitHub issue tracker](https://github.com/SDerrode/pmmforecast/issues).
Include the `pmmforecast` version (`pmmforecast.__version__`), your
Python version and platform, and, for a numerical discrepancy, the smallest
reproducing example (a parameter tuple and a short script) rather than a
description of the symptom alone.

Pull requests are welcome. For anything larger than a small fix, please open
an issue first so the approach can be agreed on before you invest time in a
patch.
