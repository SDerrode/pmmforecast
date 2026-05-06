# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- **`notebooks/tutorial_02_filter_asymptote.ipynb`** — paper Section 5.1
  walkthrough: extract $(O, P, Q)$ from a PMM, solve the quadratic for
  $\ell_1, \ell_2$, and compare with the deterministic recursion and a
  Monte-Carlo estimator for both PMM and HMM.
- **GitHub remote** at <https://github.com/SDerrode/pmmforecast> (initial push
  on 2026-05-06; default branch `main`). CI workflow now exercised on every
  push.

---

## [0.3.0] - 2026-05-06

### Added

- **`prg/tests/`** — 44 pytest test cases covering `ParamPMM` validity rules,
  the simulator's seed reproducibility and ergodic behaviour, the filter's
  recursions and PMM-vs-HMM advantage, the predictor's filter+forecast path,
  the `TheoreticalMSE` recursion (numerical match within Monte-Carlo noise),
  and CLI entry points (subprocess smoke tests).
- **`.github/workflows/ci.yml`** — three jobs on every push and PR:
  ruff lint, pytest matrix (Python 3.10 / 3.11 / 3.12, with coverage upload),
  and `python -m build` of wheel + sdist.
- **`notebooks/tutorial_01_pmm_vs_hmm.ipynb`** — first walkthrough of the
  package: simulate a PMM trajectory, filter under PMM and HMM hypotheses,
  forecast, and overlay the closed-form theoretical MSE on the empirical
  estimate.

### Changed

- **`os.path.*` → `pathlib.Path`** — internal IO refactored to use
  `pathlib`. Public APIs unchanged.
- **`pyproject.toml`** ships a `[tool.pytest.ini_options]` block (testpaths,
  filtered SciPy `disp` deprecation warning) and lifts `E702` to the
  ignored-rules list (compact math triplets are intentional).

### Fixed

- `ParamPMMGenerator._PRESETS` typed as `ClassVar[dict]` to silence the
  `RUF012` mutable-class-default warning.

---

## [0.2.0] - 2026-05-06

Initial public release. The repository implements the algorithms from:

> Marc Escudier, Ikram Abdelkefi, Clément Fernandes, Wojciech Pieczynski.
> **Forecasting with Pairwise Gaussian Markov Models**.
> 8th IEEE Int. Conf. on Mathematics and Computers in Sciences and Industry
> (CMCSI 23), Oct. 2023, Athens, Greece. DOI 10.1109/MCSI60294.2023.00009.

### Added

- **AGPL-3.0 license** (`LICENSE`) and **paper citation** (`CITATION.cff`).
- **Python package layout** (`prg/`) installable via `pip install .`:
  - `prg/classes/` — modelling and inference classes:
    `ParamPMM`, `ParamPMMGenerator`, `PMMSimulator1D`, `PMMFilter1D`,
    `PMMPredictor1D`, `TheoreticalMSE`, `GridAnalysis`.
  - `prg/utils/` — `parser`, `plot`, `plot_settings`, `io`.
  - `prg/run_simulator.py`, `prg/run_filter.py`, `prg/run_predictor.py`,
    `prg/run_theoretical_error.py`, `prg/run_grid_analysis.py` —
    CLI entry points wired through `[project.scripts]` in `pyproject.toml`
    (`pmmforecast-simulate`, `pmmforecast-filter`, `pmmforecast-predict`,
    `pmmforecast-therror`, `pmmforecast-grid`).
- **`pyproject.toml`** (hatchling build backend, ruff lint config, AGPL-3.0).
- **`requirements.txt`** with version floors.
- **`README.md`** with installation, quick start, programs description,
  paper reproducibility section and citation block.
- **`update_readme_structure.sh`** — regenerates the auto folder-tree section
  in `README.md` between the `<!-- PROJECT_STRUCTURE_START -->`
  and `<!-- PROJECT_STRUCTURE_END -->` markers.
- **`archive/legacy_scripts/`** — frozen French analysis scripts from the
  pre-package era (`commandes.sh`, `test_Annexe_2.py`, `test_Section_42.py`,
  `test_Sections_5_6.py`, `testSymb_Section_5.py`, `test.py`); kept for
  reference, no longer wired to the public API.

### Changed

- **All identifiers, docstrings and comments translated to English.**
  Class names follow PascalCase (`PMMSimulator1D`); methods and variables
  follow snake_case (`simulate_generator`, `n_samples`, `start_predict_index`).
- Old French-named modules (`PMM_Simul1D.py`, `PMM_Filter1D.py`,
  `PMM_Predict1D.py`, `PMM_ThMSEError.py`, `GridResultAnalysis.py`,
  `tools/`, `settings/`) reorganised into `classes/` + `utils/` and replaced
  by thin CLI shims under `run_*.py`.
- `.gitignore` extended with `data/`, `lzma/`, `dist/`, `build/`,
  `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`.
- GitHub homepage set to <https://github.com/sderrode/PMMforecast>.

### Fixed

- **`ParamPMM` rejected every model on recent SciPy releases.** The original
  `__set_A_BBt` relied on `warnings.filterwarnings('error')` at import time,
  which turned SciPy's `disp=False` deprecation notice into a fatal exception
  inside `sp.linalg.sqrtm` and propagated as `is_valid() == False`. The new
  `_set_a_bbt` only escalates `RuntimeWarning` and `LinAlgWarning` to errors;
  it tolerates SciPy's tuple/scalar return shape variants.
