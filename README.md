# pmmforecast

Bayesian forecasting with **Pairwise Gaussian Markov Models (PMM)** — companion code for:

> Marc Escudier, Ikram Abdelkefi, Clément Fernandes, Wojciech Pieczynski.
> **Forecasting with Pairwise Gaussian Markov Models**.
> 8th IEEE Int. Conf. on Mathematics and Computers in Sciences and Industry
> (CMCSI 23), Oct. 2023, Athens, Greece.
> [DOI 10.1109/MCSI60294.2023.00009](https://doi.org/10.1109/MCSI60294.2023.00009)
> · [HAL hal-04450999](https://hal.science/hal-04450999v1)
> · [arXiv 2402.07532](https://arxiv.org/abs/2402.07532).

The package implements the simulation, filtering, prediction and theoretical
MSE recursions for stationary 1D PMMs (zero mean, unit variance) and compares
them against the corresponding Hidden Markov Model (HMM) baseline.

---

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Tutorials](#tutorials)
- [Programs](#programs)
- [Reproducing the Paper](#reproducing-the-paper)
- [Configuration](#configuration)
- [Logging](#logging)
- [Tests](#tests)
- [Folders Structure](#folders-structure)
- [Citation](#citation)
- [License](#license)

---

## Installation

### From source

```bash
git clone https://github.com/sderrode/PMMforecast.git
cd PMMforecast
pip install .
```

### Development install

```bash
pip install -e ".[dev]"
```

### Requirements

- Python ≥ 3.10
- numpy, scipy, matplotlib, pandas, tqdm

---

## Quick Start

```python
from prg.classes import ParamPMM, PMMSimulator1D, PMMFilter1D, PMMPredictor1D

# 5-parameter PMM (a, b, c, d, e). HMM corresponds to c=a*b**2, d=e=a*b.
a, b = 0.9, -0.2
params = ParamPMM(a, b, a * b * b, a * b, a * b - 0.4)

# Simulate 100 samples of (X_n, Y_n).
simulator = PMMSimulator1D(params, n_samples=100)
trajectory = list(simulator.simulate_generator())

# Filter then forecast from index 50 onwards.
predictor = PMMPredictor1D(params, params, params, n_samples=100, start_predict_index=50)
predictor.set_seed(42)
mse_predict, mse_x, mse_y = predictor.run(exp_id=0)
print(f"Prediction MSE = {mse_predict:.3f}")
```

Or use the CLI entry points installed with the package:

```bash
pmmforecast-simulate --n-samples 1000000 --n-exp 10
pmmforecast-filter   --n-samples 80 --n-exp 500
pmmforecast-predict  --n-samples 80 --start-predict-index 40 --n-exp 100 --plot
pmmforecast-therror  --n-samples 80 --start-predict-index 40 --plot
pmmforecast-grid     --grid-samples 10 --n-samples 20 --start-predict-index 10
```

For an interactive Qt GUI (sliders for $(a,b,c,d,e)$, embedded matplotlib panel,
TOML round-trip):

```bash
pip install -e ".[gui]"
pmmforecast-gui
```

---

## Tutorials

| # | Notebook | Description |
|---|----------|-------------|
| 01 | [`tutorial_01_pmm_vs_hmm.ipynb`](notebooks/tutorial_01_pmm_vs_hmm.ipynb) | End-to-end walkthrough: simulate a PMM, filter under PMM and HMM hypotheses, forecast, and overlay the closed-form theoretical MSE on the empirical estimate. |
| 02 | [`tutorial_02_filter_asymptote.ipynb`](notebooks/tutorial_02_filter_asymptote.ipynb) | Paper Section 5.1 — closed-form filter MSE asymptote: extract $(O, P, Q)$, solve the quadratic for $\ell_1, \ell_2$, and compare with the deterministic and Monte-Carlo recursions for both PMM and HMM. |
| 03 | [`tutorial_03_prediction_asymptote.ipynb`](notebooks/tutorial_03_prediction_asymptote.ipynb) | Paper Section 6 — prediction-covariance Lyapunov equation: build the $\Lambda$ matrix from the $\alpha_i$'s, solve $\Lambda\,\Sigma_\infty = \beta$ in closed form, and verify the deterministic recursion converges at rate $\rho(A)^{2k}$. |
| 04 | [`tutorial_04_grid_scan.ipynb`](notebooks/tutorial_04_grid_scan.ipynb) | Sweep a $3^5$ grid of $(a,b,c,d,e)$ in-memory, feed the results to `GridAnalysis`, and surface the structurally interesting cohorts (det $BB^\top = 0$, det $A = 0$, constant filter MSE, etc.). Mirrors what `pmmforecast-therror --grid-samples …` does on disk. |

---

## Programs

| CLI                       | Module                          | Purpose |
|---------------------------|---------------------------------|---------|
| `pmmforecast-simulate`    | `prg.run_simulator`             | Simulate samples from a 1D PMM and report empirical means. |
| `pmmforecast-filter`      | `prg.run_filter`                | Simulate and Bayesian-filter under PMM and HMM hypotheses; compare MSE. |
| `pmmforecast-predict`     | `prg.run_predictor`             | Filter until `start_predict_index`, then forecast; save trajectories and per-step MSE. |
| `pmmforecast-therror`     | `prg.run_theoretical_error`     | Closed-form MSE recursion (single model or grid scan); pickle the results. |
| `pmmforecast-grid`        | `prg.run_grid_analysis`         | Inspect grid-scan output (degenerate determinants, asymptotes, etc.). |
| `pmmforecast-gui`         | `prg.gui`                       | Interactive PyQt6 window — sliders for $(a,b,c,d,e)$, embedded matplotlib panel, TOML round-trip. Requires the `[gui]` extras. |

The underlying classes live in `prg/classes/`:

- `ParamPMM`, `ParamPMMGenerator`, `check_th_pmm_hmm`, `check_cov_matrix`
- `PMMSimulator1D` — 1D PMM sampler (with reproducible seeding).
- `PMMFilter1D` — Bayesian filter, exposes `var_filter_generator` and `filter_generator`.
- `PMMPredictor1D` — filter+forecast, exposes `predict_generator` and `var_predict_generator`.
- `TheoreticalMSE` — closed-form MSE recursion implementing eq. (18)–(24) of the paper.
- `GridAnalysis` — post-hoc inspection of the saved LZMA-pickled grid scans.

Plotting utilities are in `prg/utils/plot.py` (`PlotManager`).

---

## Configuration

Every CLI accepts a `--config session.toml` flag. The TOML file groups every
parameter that defines a reproducible run, and any flag passed on the command
line overrides the file. Sections may be omitted; their dataclass defaults
apply.

```toml
[model]
a = 0.5454545454545454
b = 0.2727272727272727
c = 0.09090909090909091
d = 0.9090909090909092
e = 0.9090909090909092

[simulation]
n_samples = 200
n_exp = 1
seed = 0xdeadbeef          # optional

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
```

Programmatic API:

```python
from prg.utils import SessionConfig, load_session, save_session

session = load_session("session.toml")
print(session.model.as_tuple())
session.simulation.n_samples = 1000
save_session(session, "session_modified.toml")
```

Validation is strict: unknown sections, unknown keys, malformed TOML, or bad
override paths raise `prg.utils.ConfigError`.

---

## Logging

The package exposes a `pmmforecast` logger with a child per module
(`pmmforecast.classes.pmm_filter`, `pmmforecast.run_predictor`, …). Library
use stays silent thanks to a `NullHandler` attached at import time; CLI use
opts in via `setup_logging`.

Verbose mapping:

| `--verbose` | Level     | What you see                                                              |
|-------------|-----------|---------------------------------------------------------------------------|
| `0`         | `WARNING` | only invalid tuples, slow-mixing models, overshoot of the marginal variance |
| `1` (def)   | `INFO`    | run summary (model + size + final MSEs) and the warnings above            |
| `2`         | `DEBUG`   | + per-experiment seed and final MSE                                       |

Add `--log-file logs/run.log` to also archive every record at `DEBUG` level.

Programmatic:

```python
from prg.utils import setup_logging, get_logger
setup_logging(verbose=2)
log = get_logger(__name__)
log.info("ready")
```

---

## Reproducing the Paper

The single-model figures of the paper are produced by combining
`pmmforecast-predict` and `pmmforecast-therror`:

```bash
# Numerical mean MSE vs. theoretical MSE for one model
pmmforecast-predict --n-samples 80 --start-predict-index 40 --n-exp 100000 --plot
pmmforecast-therror --n-samples 80 --start-predict-index 40 --plot --predict-threshold 0.01
```

The 5-D parameter sweep (a, b, c, d, e) ∈ grid<sup>5</sup>:

```bash
pmmforecast-therror --n-samples 60 --start-predict-index 61 --grid-samples 10 --predict-threshold 0.01
pmmforecast-grid    --grid-samples 10 --n-samples 60 --start-predict-index 61
```

Outputs: figures under `data/Plot/`, intermediate numpy bundles under `data/Numpy/`,
LZMA-compressed grid results under `lzma/`.

> A LaTeX companion report with detailed derivations of the paper's equations
> is provided in [`docs/PMCParametersAnalysis/`](docs/PMCParametersAnalysis/).

---

## Tests

```bash
pip install -e ".[dev]"
pytest prg/tests/ -v
```

The 44 test cases cover the `ParamPMM` validity rules, the simulator's seed
reproducibility, both filter and predictor MSE invariants, the `TheoreticalMSE`
recursion (matched against a Monte-Carlo estimator within statistical bounds),
and a subprocess smoke test on every CLI entry point.

CI on every push and PR runs ruff lint + **mypy type check** + pytest matrix
on Python 3.10 / 3.11 / 3.12 + a `python -m build` wheel/sdist build (see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml)). Type checking uses
the *balanced* mypy preset (annotated signatures everywhere, ``Any`` allowed
on external scipy/matplotlib surfaces).

---

## Folders Structure

<!-- PROJECT_STRUCTURE_START -->
```text
./
├── archive/
│   └── legacy_scripts/
│       ├── README.md
│       ├── commandes.sh
│       ├── test.py
│       ├── testSymb_Section_5.py
│       ├── test_Annexe_2.py
│       ├── test_Section_42.py
│       └── test_Sections_5_6.py
├── docs/
│   ├── PMCParametersAnalysis/
│   │   ├── Macros.tex
│   │   ├── Macros1.tex
│   │   ├── PMCParametersAnalysis.bib
│   │   ├── PMCParametersAnalysis.pdf
│   │   └── PMCParametersAnalysis.tex
│   ├── Slides/
│   │   ├── Prediction_PMM_V3.pdf
│   │   ├── Prediction_PMM_V3.pptx
│   │   ├── Prediction_vs_Filtrage_V1.pptx
│   │   ├── Prediction_vs_Filtrage_V2.pptx
│   │   ├── Prédiction_PMM_V1.pptx
│   │   └── Prédiction_PMM_V2.pptx
│   ├── README.md
│   ├── Stochastic_process.pdf
│   ├── matrixcookbook.pdf
│   └── mcsi2023.pdf
├── notebooks/
│   ├── tutorial_01_pmm_vs_hmm.ipynb
│   ├── tutorial_02_filter_asymptote.ipynb
│   ├── tutorial_03_prediction_asymptote.ipynb
│   └── tutorial_04_grid_scan.ipynb
├── prg/
│   ├── classes/
│   │   ├── __init__.py
│   │   ├── grid_analysis.py
│   │   ├── param_pmm.py
│   │   ├── pmm_filter.py
│   │   ├── pmm_predictor.py
│   │   ├── pmm_simulator.py
│   │   └── pmm_theoretical.py
│   ├── gui/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   └── main_window.py
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── conftest.py
│   │   ├── test_cli.py
│   │   ├── test_config.py
│   │   ├── test_exceptions.py
│   │   ├── test_grid_analysis.py
│   │   ├── test_gui.py
│   │   ├── test_param_pmm.py
│   │   ├── test_pmm_filter.py
│   │   ├── test_pmm_predictor.py
│   │   ├── test_pmm_simulator.py
│   │   └── test_pmm_theoretical.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── exceptions.py
│   │   ├── io.py
│   │   ├── log.py
│   │   ├── parser.py
│   │   ├── plot.py
│   │   └── plot_settings.py
│   ├── __init__.py
│   ├── run_filter.py
│   ├── run_grid_analysis.py
│   ├── run_predictor.py
│   ├── run_simulator.py
│   └── run_theoretical_error.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── README.md
├── mkdocs.yml
├── pyproject.toml
├── requirements.txt
└── update_readme_structure.sh
```
<!-- PROJECT_STRUCTURE_END -->

Run `./update_readme_structure.sh` to refresh the block above from
`git ls-files`.

---

## Citation

```bibtex
@inproceedings{escudier2023forecasting,
  author    = {Escudier, Marc and Abdelkefi, Ikram and Fernandes, Cl\'{e}ment
               and Pieczynski, Wojciech},
  title     = {Forecasting with Pairwise Gaussian Markov Models},
  booktitle = {2023 8th International Conference on Mathematics and Computers
               in Sciences and Industry (CMCSI)},
  publisher = {IEEE},
  year      = {2023},
  doi       = {10.1109/MCSI60294.2023.00009},
  url       = {https://hal.science/hal-04450999v1},
}
```

A `CITATION.cff` is also provided at the repo root for GitHub's "Cite this
repository" widget.

---

## License

Distributed under the **GNU Affero General Public License v3.0 or later**
(AGPL-3.0-or-later) — see [`LICENSE`](LICENSE).
