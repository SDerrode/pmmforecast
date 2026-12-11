# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [0.25.2] - 2026-12-11

Tests and documentation only : **no change in the code or in numerical results.**

### Added

- **Cross-check against awesomePKF** (`pmmforecast/tests/test_cross_awesomepkf.py`) :
  the PMM filter must give the same filtered and predicted means as the
  independent `Linear_PKF` of awesomePKF (the 1-D PMM is its special case),
  on four models, with complete data, scattered gaps, a 40-step outage and a
  gap at the end. Agreement measured below 1e-15 (tolerance 1e-12). It also
  checks that awesomePKF reads the tuple `(a, b, c, d, e)` with the same
  convention as `ParamPMM` (with `d` and `e` swapped the filters differ by
  1.04). `awesomepkf>=2.18` joins the `[dev]` and `[all]` extras ; the test is
  skipped when it is not installed.
- README section **"Related libraries"** : how pmmforecast relates to awesomePKF,
  awesomePMC and awesomeTMC, with their software DOIs, and a pointer to
  awesomePKF for smoothing and EM learning of a PMM.

### Changed

- Docstrings use plain inline code instead of Sphinx roles (`:meth:`, `:class:`,
  …), which the API site showed raw, and Markdown display math instead of
  `.. math::`.

---

## [0.25.1] - 2026-12-02

### Changed

- Software author in the package metadata: Stéphane Derrode, as in `CITATION.cff` and `codemeta.json` (the
  metadata listed the four authors of the companion CMCSI 2023 paper, which remains the preferred citation).
- PyPI metadata: development status "5 - Production/Stable" (was "4 - Beta"), Python 3.13 and 3.14 declared,
  license given as the SPDX expression `AGPL-3.0-or-later` (PEP 639, hatchling ≥ 1.27) instead of the full
  license text. The CI test matrix covers the declared versions, Python 3.10 to 3.14.

### Added

- `codemeta.json` (CodeMeta 3.0), so that HAL can pre-fill software deposits.
- Zenodo software DOI (concept DOI
  [10.5281/zenodo.24728232](https://doi.org/10.5281/zenodo.24728232), all
  versions ; 0.25.0 is 10.5281/zenodo.24728233) : README badge,
  `CITATION.cff` (`doi`, `identifiers`, `repository-artifact`) and the docs
  home page.

### Fixed

- Math in the README and tutorial 09 now renders on GitHub, which rejects the
  `\operatorname` macro : `\mathrm{tr}\,A` and `\mathrm{Var}` instead.

### Removed

- The README's "Folders Structure" section and `update_readme_structure.sh`,
  which only regenerated it.

---

## [0.25.0] - 2026-12-01

**First public release**, aligned on the other awesome* repositories : the
repository is public, the package is published on PyPI and an API reference
site is online. **Breaking change: the import package is renamed `prg` →
`pmmforecast`.** No change in numerical results, except the corrected
`paper_section1` reference model below.

### Added

- **PyPI publication** (`.github/workflows/publish.yml`) : a published GitHub
  Release uploads to PyPI with Trusted Publishing (no stored token, approval
  required in the `pypi` environment) after checking that the tag is
  `v` + `pmmforecast.__version__` ; a manual run uploads to TestPyPI. The README
  shows the PyPI badges and `pip install pmmforecast`.
- **API documentation site** — MkDocs + Material + mkdocstrings, built from
  `apidoc/` (`mkdocs.yml` rewritten for the project), checked by a new `docs` CI
  job in strict mode and deployed to <https://sderrode.github.io/pmmforecast/>
  by `.github/workflows/pages.yml` on every published release. New `[docs]`
  extra.
- `.zenodo.json` (software DOI on each release), `CONTRIBUTING.md`,
  `.github/dependabot.yml` (weekly pip and Actions updates).

### Changed

- **The import package is now `pmmforecast`**, like the distribution
  (`import pmmforecast`, `from pmmforecast.inference import PMMFilter1D`, …).
  The previous name `prg` clashed with the `prg` package of `awesomepkf`: the
  two libraries could not be installed in the same environment (needed by the
  `markov-mcp` agent). Console scripts (`pmmforecast-*`) are unchanged.
  `get_logger` no longer remaps `prg.*` logger names.
- `CITATION.cff`: the software author is S. Derrode (with ORCID) ; the paper
  authors stay in `preferred-citation`, without e-mail addresses. Fixed the
  repository URL.
- README : absolute links (they render on PyPI too), updated test and notebook
  counts, regenerated folder tree (`update_readme_structure.sh` now lists the
  notebooks and always draws Unicode branches).
- CI and Pages actions bumped (`deploy-pages` and `upload-pages-artifact` v5) ;
  `tomli >= 2.5.0` on Python < 3.11.

### Fixed

- **`paper_section1` reference model** : `d` was stored as `ab = -0.18`,
  contradicting the model's own rationale, tutorial 00 and the Table 1
  reproduction, which all use `d = ab - 0.2 = -0.38`. `d` and `e` are now
  written as `ab - 0.2` and `ab - 0.4`. Results obtained with
  `get_reference_model("paper_section1")` change accordingly.

### Removed

- **Third-party documents, internal notes and slides, from the files and from
  the whole git history** (history rewritten before the repository went
  public): `docs/Stochastic_process.pdf` (a course formula sheet),
  `docs/matrixcookbook.pdf` (Petersen & Pedersen), `docs/mcsi2023.pdf` (the
  IEEE-published paper ; the README links to its DOI, HAL and arXiv versions),
  `docs/related_work/` (internal research notes), `docs/Slides/` and
  `save/archive/` (retired scripts, superseded by tutorial 06).

### Migration

- Replace `prg` by `pmmforecast` in imports, e.g.
  `sed -i 's/\bprg\b/pmmforecast/g' your_files.py`.

---

## [0.24.0] - 2026-09-24

`O(n)` theoretical excess MSE of the HMM and a missing-data tutorial. **No change in
results.**

### Added

- **Tutorial 09, section 5 "Missing observations"** — refits a persistent PMM
  with 10 % random gaps plus a 40-step outage, filters through the gaps with
  `filter_state` (95 % intervals cover 96 % of the hidden values ; RMSE 0.34
  vs 1.07 for the series mean) and forecasts with `forecast`.
- **`TheoreticalMSE.compute_instant_mse_diff_vs(other_params)`** — excess MSE
  of the filter / predictor built on `other_params` (typically the HMM), in
  `O(n)` time and memory. It propagates the `4 x 4` covariance of
  `(X_n, Y_n, e_PMM_n, e_HMM_n)` instead of building the `Gamma` table and the
  dense `E[Y_i Y_j]` matrix. Equal to the `compute_gamma` +
  `compute_instant_mse_diff` path to 1e-15 ; 3.2 s -> 0.02 s at `n = 2 000`,
  0.3 s at `n = 21 600` (the old path needs several GB there). `run_one_experiment`
  (`pmmforecast-theoretical`) and the GUI now use it ; tutorials 00 and 01 keep
  the paper-faithful path.

### Changed

- **`TheoreticalMSE` no longer builds the dense `n x n` `E[Y_i Y_j]` matrix in
  its constructor** (3.7 GB at `n = 21 600`) ; it is built on the first call to
  `compute_instant_mse_diff` only. `compute_th_mse_for_pmm` is now usable on
  long series.

---

## [0.23.0] - 2026-09-24

Missing-data support for `Y`. **No change in results on complete data.**

### Added

- **Missing observations (`NaN`) in `Y`.** The filter treats a `NaN` as a
  missing value : it predicts without updating (`E[Z_n] = A E[Z_{n-1}]`,
  `Var[Z_n] = A Var[Z_{n-1}] A^T + BB^T`) and resumes the usual update at the
  next observation. Checked against exact Gaussian conditioning on the whole
  trajectory (agreement to 1e-15) for gaps at the start, middle and end.
  - `PMMFilter1D.filter_observations` accepts `NaN` (same outputs as before on
    complete data).
  - New `PMMFilter1D.filter_state(y)` returns a `FilterState` with the
    predicted and filtered mean / covariance of `Z = (X, Y)` (so the value of
    a missing `Y_n` is predicted too), the observed mask and the NLL.
  - New `PMMFilter1D.forecast(y, horizon)` returns the mean / covariance of
    `Z_{N+1..N+h}` given the observed values, including when the series ends
    with a gap.
  - `neg_log_likelihood_y_only` and `estimate_pmm_mle_y_only` accept `NaN`
    (needs at least 5 observed values). About 25 ms per likelihood evaluation
    at `n = 21 600` with gaps (1 ms without), about 11 s for a full fit.
  - `standardise(..., allow_missing=True)` standardises the observed values and
    keeps the `NaN` in place.

### Changed

- `NaN` in `Y` no longer raises in the filter and the Y-only estimator ; `±inf`
  still does. The joint `(X, Y)` estimators, the LRT and the diagnostics still
  reject `NaN` (error message now points to the Y-only path).

---

## [0.22.3] - 2026-09-24

Performance release for the Y-only estimator. **No change in results.**

### Changed

- **`neg_log_likelihood_y_only` is about 250x faster on long series** (0.26 s
  down to 1 ms per evaluation at `n = 21 600`), with identical results (relative
  difference below 1e-14 against the step-by-step `PMMFilter1D` computation, on
  the same `+inf` conventions). The data-independent variance recursion now runs
  in scalars up to its fixed point, the mean recursion becomes a linear filter
  (`scipy.signal.lfilter`) on the converged tail, and the likelihood terms are
  summed in one vectorised pass. A full `estimate_pmm_mle_y_only` fit on a
  21 600-sample series takes about 1 s (two fits took 18-29 min each in the
  external study that reported it). No API change ; the analytic gradient and
  the 3-parameter `(c, tr A, det A)` parametrisation remain open ideas.

---

## [0.22.2] - 2026-09-24

Robustness and documentation fixes for the Y-only estimator, following an
external forecasting study. **No change to the joint estimators, the filter,
the predictor or the paper results.**

### Fixed

- **`estimate_pmm_mle_y_only` missed the maximum on persistent series.** The
  default start `(0.5, 0.3, 0.1, 0.4, 0.2)` (and the random restarts) could
  converge to a region whose likelihood is below that of the AR(1) sub-model
  (e.g. NLL -1230.2 vs -1243.6 for the true tuple on a simulated AR(1) with
  `c = 0.99`). Unless `x0` is given, the optimiser is now also started from
  `(0.5, 0.3, r, 0.3 r, 0.3 r)` with `r` the lag-1 autocorrelation of the
  standardised series (clipped to `[-0.999, 0.999]`) and the best likelihood is
  kept, so the default call now runs one extra optimisation; an explicit
  `x0` is used as-is. A warning is logged if the returned fit is still worse
  than the AR(1) sub-model. The returned tuple can differ from 0.22.1's.
- **Missing values now fail with a clear `ValueError`.** A single NaN used to
  poison `standardise`, silently return `+inf` from every likelihood
  evaluation, and end in a bare `AssertionError` after thousands of scipy
  warnings. `standardise`, `neg_log_likelihood_y_only` and therefore every
  estimator now raise `ValueError("... contains k missing or non-finite
  value(s) ...")`. Missing-data support in the filter is not implemented.

### Documentation

- **Identifiability of the Y-only fit is weaker than stated.** The law of `Y`
  depends on the tuple only through `(c, tr A, det A)` (`Y` is a Gaussian
  ARMA(2, 1)), so a 2-dimensional set of tuples shares the same likelihood ;
  the sign flip `(b, d, e) -> -(b, d, e)` and the swap `d <-> e` are just two
  members. Corrected in the `estimate_pmm_mle_y_only` docstring, the module
  docstring, tutorial 09 and the property-test docstrings. The estimated tuple
  is not interpretable on its own ; only `Y` forecasts are.
- **`TheoreticalMSE`.** `compute_th_mse_for_pmm()[0]` is the squared error of
  **X** ; the theoretical MSE of the **Y** forecast is `[1][:, 1, 1]`. The
  docstring now says so, and warns that the constructor builds a dense
  `n x n` Toeplitz matrix (350 MB at `n = 6 570`, 3.7 GB at `n = 21 600`).

### Added

- Tests: NaN/inf rejection, persistent-series fit not worse than the AR(1)
  sub-model, equivalence-class invariance of the Y-only NLL, and an exact
  oracle: `Y` is an AR(1) iff `(d - b c)(e - b c) = 0`, in which case the
  Y-only NLL equals the closed-form AR(1) likelihood (agreement to 1e-9).

### Removed

- **All PyPI publication material.** The project is not published on PyPI and
  will not be. Deleted `.github/workflows/publish.yml`; the README no longer
  shows the PyPI badge or the `pip install pmmforecast` instructions and
  documents the install from a git clone (`pip install -e ".[extras]"`)
  instead; the tutorial 12 hint and a `pyproject.toml` comment were updated
  accordingly. Older CHANGELOG entries are left as-is (historical record).

---

## [0.22.1] - 2026-09-19

Bug-fix release. **Paper results are unaffected** : Table 1 and every X-side
quantity (`mse_predict`, `mse_x`, filtering, forecast variance, estimation,
tests, theoretical MSE) are unchanged. Only the Y-side MSE was wrong. Upgrade
if you used `mse_y` from `PMMPredictor1D.run` or the `…_Y` outputs of
`run_predictor.py` produced by 0.22.0 or earlier ; those should be regenerated.

### Changed

- **`PMMPredictor1D.predict_generator` now yields 7-tuples instead of
  6-tuples.** The new last element is `E[Y_n | Y_1^n]` (or its forecast).
  Code that unpacks a fixed 6 elements (`a, b, c, d, e, f = row`) must be
  updated ; index-based access to columns 0–5 keeps working.

### Fixed

- **`PMMPredictor1D.run` returned a wrong `mse_y`.** It squared the difference
  between `y_n` and column 4 of the predictor table, which is `Cov[X, Y]`, not
  a forecast of `Y`; the `…_Y` curves and arrays written by `run_predictor.py`
  (`NumInstantMeanMSE_FilterPredict_Y`, `*_tabMeanMSEInstantFilterPredict_Y`)
  were therefore not Y forecast errors. `predict_generator` now yields a 7th
  column, `E[Y_n | Y_1^n] = y_n` up to the split and the Y forecast
  `[A^k (E[X_n | Y_1^n], y_n)]_Y` after it, and `mse_y` is computed from it
  (zero up to the split). Columns 0–5 are unchanged. New tests: `mse_y` equals
  the squared Y forecast error, the forecast equals `A^k` applied to the split
  state, and the 95 % Y prediction interval covers at 95 % (500 runs).

---

## [0.22.0] - 2026-05-08

PyPI-ready release. No breaking change to the public API ; the focus is
**packaging, distribution and presentation**.

### Added

- **`.github/workflows/publish.yml`** — GitHub Actions workflow that
  builds the sdist + wheel and publishes to PyPI (or TestPyPI) via
  **PyPI Trusted Publishing** (OpenID Connect, no API token stored).
  Triggers automatically when a GitHub Release is published, or
  manually via ``workflow_dispatch`` for a TestPyPI dry-run.
- **README badges** — PyPI version, Python versions, CI status,
  license, DOI, ruff style. Plus a new "Why pmmforecast ?" section
  with a feature checklist (simulation, filtering, MLE, hypothesis
  testing, diagnostics, asymptotic theory, 13 tutorials,
  reproducibility).
- **`pip install pmmforecast` in the README** — replaces the
  "git clone + pip install ." instructions as the recommended path.
  Documents all four extras (``[gui]``, ``[bench]``, ``[dev]``,
  ``[all]``) with their purpose.

### Changed

- **`pyproject.toml`** :
  - ``Development Status`` lifted from ``3 - Alpha`` to
    ``4 - Beta`` (the package has shipped 21 minor releases, has
    223 tests + 73 nbval cells, and a full audit pipeline).
  - Classifiers expanded : *Information Analysis*, *OS Independent*,
    ``Typing :: Typed``, the AGPLv3+ classifier corrected to
    ``GNU Affero General Public License v3 or later (AGPLv3+)``.
  - ``[project.urls]`` consolidated into a single block exposing
    Homepage, Documentation, Repository, Issues, Changelog and the
    paper DOI.
  - ``[tool.hatch.build.targets.wheel]`` now excludes ``prg/tests/``
    — end-user wheels were 35 % smaller after this change. Tests
    stay in the sdist and in the development install.
  - ``[tool.hatch.build.targets.sdist]`` ``include`` lists the
    LaTeX companion sources (``Sections/*.tex``, ``.bib``, macros)
    so users get the full theoretical report when they pull the
    source distribution.

### Verified

- ``python -m build`` produces a 149 KB wheel + 187 KB sdist that
  both pass ``twine check``. The wheel installs cleanly with
  ``pip install dist/pmmforecast-0.22.0-py3-none-any.whl``.

### Backlog

The package is now ready to ship its first PyPI release. **Trusted
Publishing must be configured once on PyPI** by the maintainer —
see https://docs.pypi.org/trusted-publishers/. Open items :

- ``C.1`` (multidim) — separate ``prg.multidim`` package, ``X, Y
  ∈ R^d``. Largest open scientific item.
- Phase-4 ``#4`` MkDocs / GitHub Pages site for auto-generated API
  documentation.

---

## [0.21.0] - 2026-05-07

Closes Tier C of the second scientific-content audit (T3, T5).
Two new tutorials applying the full pipeline to a real public-
domain dataset and benchmarking against the broader Python time-
series ecosystem.

### Added

- **`tutorial_11_real_dataset.ipynb`** (T3) — applies the full
  estimation → diagnostics → forecasting pipeline to the
  Box-Jenkins **AirPassengers** monthly series (1949-1960, 144
  obs, embedded directly so the notebook is self-contained).
  Y-only MLE with multi-start (`n_restarts=8`) on log-detrended-
  deseasonalised residuals ; Hessian-based 95 % CI on every
  parameter ; AIC/BIC vs HMM-constrained fit ; out-of-sample MSE
  on the held-out last 24 months.
- **`tutorial_12_external_benchmarks.ipynb`** (T5) — positions
  the PMM filter against `statsmodels.SARIMAX` (ARMA(1,0)) and
  `statsmodels.UnobservedComponents` (local-level) on the same
  test set. Same dataset, same train/test split, same one-step-
  ahead MSE metric. Cells gracefully skip when ``statsmodels``
  is not installed (with a clear "install with [bench] extras"
  notice).
- **`[bench]` extras** — new optional install target for the
  external benchmark dependencies. Currently just
  ``statsmodels >= 0.14``. Run ``pip install pmmforecast[bench]``
  to enable Tutorial 12.

### Quality gates

- mypy clean, ruff check + format clean.
- 223 unit tests + 1 slow + **73 nbval cells** (was 60, +13 from
  the two new tutorials).
- Coverage **86 %** (real-code, threshold 83 %).

### Backlog

Closes the second scientific-content audit Tier C **except** C.1
(multidimensional case, the only item the user explicitly removed
from the audit scope). The remaining open items are :

- **C.1** (multidim) — separate ``prg.multidim`` package, ``X, Y
  ∈ R^d``. Largest open item.
- **Phase-4 deferrals** — #2 PyPI publish workflow, #4 MkDocs.

---

## [0.20.0] - 2026-05-07

Closes the **Tier B** items of the second scientific-content audit
(S5, V1, L1). All additions are non-breaking; the LaTeX companion
gains a fully-corrected and sympy-verified Section 3.

### Added — public API

- **`estimate_pmm_mle_y_only(..., n_restarts=N, seed=0)`** (S5) —
  multi-start optimisation. With ``n_restarts > 1``, the first
  attempt starts from ``x0`` (or the well-conditioned default) and
  the remaining ``N - 1`` attempts start from random tuples drawn
  uniformly in ``[-0.7, 0.7]^5`` (rejected if non-constructible).
  The minimum across all restarts is retained. Mitigates the local-
  minima sensitivity that Tutorial 09 explicitly flagged.

### Added — tests

- **`test_pmm_predictor.TestPredictionIntervalCoverage`** (V1) — under
  a well-specified PMM, the 95 % credible interval ``[E[X_{n+k}|Y_1^n]
  ± 1.96 √Var[...]]`` covers the true ``X_{n+k}`` at empirical 95 %
  on 500 simulated trajectories. The Bayesian / predictive analogue
  of ``test_theoretical_matches_numerical_filtering`` on the MSE.
- **`test_section3_decomposition`** (L1 regression guard) —
  parametrised across 4 reference tuples, locks in the identity
  ``D_2^HMM = C_1 + C_2 - C_3`` to machine precision (``1e-12``).
  Plus a ``test_strict_hmm_has_no_peak`` sanity check.
- **`TestEstimatePmmMleYOnly.test_n_restarts_finds_better_or_equal_optimum`**
  (S5 sanity) — ``n_restarts > 1`` never makes the NLL worse.

### Changed — LaTeX companion (Section 3 rewrite, L1)

- **`C_3` typo fixed** — was ``e - ab`` (linear); now correctly
  ``(e - ab)^2``. The previous form would give a *negative* C_3 for
  some tuples, breaking the decomposition.
- **Two `\\todoerror` flags closed** :
  - "Les calculs de cette section n'ont pas pu aboutir !" → all
    calculations now sympy-verified at machine precision.
  - "Refaire le calcul de γ_{2,2}^PMM" → confirmed
    ``γ_{2,2}^PMM = (b - ce) / (1 - c²)`` and the duals
    ``γ_{2,2}^HMM = b/(1 + a²b²)`` and
    ``γ̃_{1,2}^PMM = e``, ``γ̃_{1,2}^HMM = ab``.
- **New ``\\subsection{Synthèse — décomposition complète et critère
    de pic}``** with the boxed formula
    ``D_2^HMM = C_1 + C_2 - C_3`` and the analytical condition
    ``C_2 - C_3 > -C_1`` for the "peak" phenomenon.

### Quality gates

- mypy clean, ruff check clean, ``ruff format --check`` clean.
- **223 unit tests** (was 215, +8) + 1 slow + **60 nbval cells**.
- Coverage **86 %** (real-code, threshold 83 %).

### Backlog

Closes scientific-audit-2 Tier B items S5, V1, L1. The two LaTeX
``\\todoerror`` flags of Section 3 are now closed; only the four
former ``\\todowarn`` flags remain in the LaTeX, all already closed
by prior releases (v0.13.0 Cauchy proofs, v0.15.0 bibliography,
v0.19.0 model 6 + det Λ factorisation). **The LaTeX companion is
now todo-free.**

Open items remaining : Tier C (T3 real dataset, T5 benchmarks vs
external packages), C.1 multidim, Phase-4 deferrals (PyPI #2,
MkDocs #4).

---

## [0.19.0] - 2026-05-07

Closes the **Tier A** items of the second scientific-content audit
(L2, L3, M1, S2, S3, T2). All additions are **non-breaking** and
expose new public functions in `prg.inference`.

### Added — public API

- **`prg.inference.aic_bic(log_likelihood, n_params, n_obs)`** —
  Akaike and Bayesian information criteria, helper for comparing
  non-nested model fits (M1).
- **`LRTResult.aic_pmm`, `aic_hmm`, `bic_pmm`, `bic_hmm`,
  `preferred_by_aic`, `preferred_by_bic`** — derived properties on
  the LRT result so callers can compare PMM and HMM by AIC/BIC in
  addition to the LRT p-value. Adds the `n_obs` field to
  :class:`LRTResult` (auto-tracked by `likelihood_ratio_test_hmm_vs_pmm`).
- **`prg.inference.compute_standard_errors(nll_fn, params, args)`** —
  asymptotic standard errors of MLE parameters via numerical Hessian
  (central-difference, ``eps = finfo.eps^{1/3}``). Returns
  ``(standard_errors, covariance)`` (S2).
- **`prg.inference.confidence_intervals(params, se, alpha=0.05)`** —
  Wald-style symmetric CIs from MLE standard errors (S2).
- **`prg.inference.diagnostics`** — new module with goodness-of-fit
  tests on PMM innovations:
  - `compute_innovations(x, y, params)` — whitened
    ``BBᵀ^{-1/2} (z_n - A z_{n-1})``.
  - `ljung_box_test(series, n_lags=10)` — autocorrelation test.
  - `jarque_bera_test(series)` — normality test (skewness +
    excess kurtosis).
  - `pmm_goodness_of_fit(x, y, params)` — runs the four-test suite
    and returns a :class:`GoodnessOfFitResult` dataclass with an
    `is_well_specified(alpha)` shortcut (S3).
- **`tutorial_10_diagnostics.ipynb`** — 13 cells walking through CIs
  on the joint MLE, the four-test goodness-of-fit suite on
  well-specified vs mis-specified data, and the diagnostic plots
  (ACF, QQ, histogram). Reuses the AR(2) dataset of Tutorial 05 to
  show how the diagnostics flag a non-PMM trajectory (T2).

### Changed — LaTeX companion

- **Section 4 — Note on model 6** (todowarn closed) : analytical
  proof that for the tuple ``(0.2, 0.5, 0.2, 0.9, 0.1)``, the
  recursion is at its asymptotic fixed point from ``n=1``: rational
  computation of $\\alpha_i, \\beta_i$ shows $-P/O = 3/4 = \\Sigma_1
  = 1-b^2$, so $\\Sigma_n = 0.75$ for all $n \\geq 1$ without
  transient (L3).
- **Section 5.2 — Factorisation $\\det \\Lambda$** (todowarn
  closed) : the sympy factorisation of the prediction-asymptote
  determinant, previously buried in tutorial 06, is now formalised
  in the LaTeX as $(1-b^2)^3 \\det \\Lambda = F_1 \\cdot F_2 \\cdot
  F_3$ with $F_1 = (ac - de) - (1-b^2) \\Leftrightarrow \\det A =
  1$ (volume-preserving), $F_2$ and $F_3$ two dual quadrics (L2).

### Test suite

- **+25 tests** : `TestAicBic` (5), `TestStandardErrors` (2),
  `TestConfidenceIntervals` (4), `TestLikelihoodRatioTest::aic_bic`
  (1), `TestComputeInnovations` (3), `TestLjungBox` (4),
  `TestJarqueBera` (3), `TestPmmGoodnessOfFit` (3).
- **215 unit tests** total + 1 slow + 60 nbval cells.

### Quality gates

- mypy clean, ruff check clean, ``ruff format --check`` clean.
- Coverage **86 %** (real-code, threshold 83 %).

### Backlog moved forward

Closes scientific-audit Tier A items L2, L3, M1, S2, S3, T2. Tier B
remains (S5 multi-start MLE, V1 prediction-CI coverage test, L1
LaTeX C₁+C₂-C₃). The two LaTeX `\\todoerror` flags in Section 3
(C₁+C₂-C₃ derivation, $\\gamma_{2,2}^{PMM}$ check) are still open.

---

## [0.18.0] - 2026-05-07

Closes the **Tier C** items of the engineering audit:
A1 (architecture split), P2 (parallel bootstrap), T3 (subprocess
coverage). Backward-compatible: the legacy ``prg.classes`` namespace
is preserved as a thin re-export layer.

### Changed (architecture)

- **`prg.classes` split into three focussed subpackages** (audit A1):
  - **`prg.models`** — :class:`ParamPMM`, :class:`PMMSimulator1D`,
    :class:`ReferenceModel`, the reference-models registry, and the
    PD-validation helpers.
  - **`prg.inference`** — :class:`PMMFilter1D`, :class:`PMMPredictor1D`,
    the estimation API (:func:`estimate_pmm_*`, :func:`neg_log_likelihood_*`,
    :func:`empirical_moments`, :func:`standardise`) and the LRT
    (:class:`LRTResult`, :func:`likelihood_ratio_test_hmm_vs_pmm`,
    :func:`bootstrap_lrt_p_value`).
  - **`prg.analysis`** — :class:`TheoreticalMSE`,
    :class:`FilterLimitQuadratic`, :class:`GridAnalysis`,
    :func:`run_one_experiment`.
  All 9 source files were ``git mv``-ed (history preserved). Internal
  imports inside ``run_*.py``, the GUI, all tests and all 9 notebooks
  updated to the new paths in a single sweep.
- **Backward-compat layer** — ``prg.classes`` and every
  ``prg.classes.<module>`` path remain valid: the package
  ``__init__.py`` re-exports the full public API from the new homes,
  and 9 thin shim modules (one ``from <new_home> import *`` line each)
  preserve the deeper paths. Existing code doing
  ``from prg.classes.param_pmm import X`` keeps working without
  modification.

### Added (engineering)

- **Parallel bootstrap LRT** (audit P2) —
  :func:`bootstrap_lrt_p_value` accepts ``n_jobs=N`` (or ``-1`` for
  all CPUs). Iterations are dispatched across processes via
  :class:`concurrent.futures.ProcessPoolExecutor`. The standard
  ``n_bootstrap=200`` gets ~3.5x speedup on a 4-core box. New test
  ``test_bootstrap_parallel_matches_sequential`` verifies that
  parallel and sequential modes produce bit-identical results
  (same per-iteration seeds, deterministic optimiser).
- **Subprocess coverage** (audit T3) — ``[tool.coverage.run]``
  gains ``parallel = true`` + ``sigterm = true``;
  ``prg/tests/conftest.py`` sets ``COVERAGE_PROCESS_START`` so the
  ``coverage.pth`` file activates measurement in every
  ``python -m prg.run_*`` subprocess invoked by ``test_cli.py``.
  Coverage on ``run_*.py`` lifts from 52-85 % to 69-93 %; total
  goes from 82 % to 85 %. ``fail_under`` raised from 80 to 83.
- **Hypothesis_test input validation** — :func:`_neg_log_likelihood_hmm`
  now raises ``ValueError`` on a wrong-shape ``ab_tuple`` (was M5 in
  the audit, deferred from v0.17.0).

### Quality gates

- mypy clean, ruff check clean, ``ruff format --check`` clean.
- 190 unit tests + 1 slow + 54 nbval cells.
- Coverage **85.20 %** (real-code, threshold 83 %).

### Migration notes

End users do not need to change anything. New code should prefer
the explicit submodule paths:

```python
# legacy (still works)
from prg.classes import ParamPMM, PMMFilter1D

# preferred since v0.18.0
from prg.models import ParamPMM
from prg.inference import PMMFilter1D
```

### Backlog

Closes engineering-audit Tier C in full (A1, P2, T3). The audit
backlog now contains only the historical Phase-4 deferrals (#2 PyPI
publish, #4 MkDocs) and the open scientific item C.1 (multidimensional
case).

---

## [0.17.0] - 2026-05-07

Closes the **Tier B** items of the engineering audit. Refactor of
``prg.classes.estimation`` to expose a clean public surface, factor
the three MLE optimiser calls behind a shared helper, narrow the
``except Exception`` clauses, and migrate the ``_FloatLike = Any``
alias to ``numpy.typing.ArrayLike``. No breaking change for end
users — the renamed symbols were private and only consumed inside
the package.

### Changed

- **Public API of `prg.classes.estimation`** (audit M1) — four
  helpers previously prefixed with an underscore are now public:
  - ``standardise(arr)``
  - ``empirical_moments(x, y)``
  - ``neg_log_likelihood_xy(params_tuple, x_arr, y_arr)``
  - ``neg_log_likelihood_y_only(params_tuple, y_arr)``

  The module gains an explicit ``__all__`` listing the public
  surface; ``prg.classes.hypothesis_test`` and the property tests
  now import the public names instead of reaching into private
  internals.
- **`_run_mle_optimiser` shared helper** (audit M3) — the three
  call sites of ``scipy.optimize.minimize`` (``estimate_pmm_mle``,
  ``estimate_pmm_mle_y_only``, and the LRT's PMM/HMM fits) now share
  a single helper that runs the optimisation and emits a uniform
  convergence-warning log. The LRT itself is decomposed into
  ``_fit_pmm_mle`` and ``_fit_hmm_mle`` so the body of
  ``likelihood_ratio_test_hmm_vs_pmm`` drops from 102 to ~30 lines.
- **Narrower exception filtering** (audit M4) — the
  ``except Exception`` in ``neg_log_likelihood_y_only`` is replaced
  with a tuple-typed ``except (ParamPMMError, NumericError,
  np.linalg.LinAlgError, ValueError)`` (defined as the module-level
  constant ``_TUPLE_REJECTED_EXCEPTIONS``). Unexpected exceptions
  now propagate instead of being silently converted to ``+inf``.
- **`_FloatLike = Any` → `numpy.typing.ArrayLike`** (audit L3) —
  type alias for "anything 1-D coercible to float array" replaced
  by the standard NumPy alias, imported under ``TYPE_CHECKING`` so
  it has no runtime cost. Public API signatures gain proper static
  array-like typing.
- **`hypothesis_test._neg_log_likelihood_hmm` validates input shape**
  (audit M5) — the function now raises ``ValueError`` on a
  wrong-shape ``ab_tuple`` instead of silently failing later inside
  the destructuring assignment.
- **LRT degrees-of-freedom magic value** — the literal ``3`` is now
  the module-level constant ``_LRT_DOF`` with a comment explaining
  it as ``5 PMM − 2 HMM free parameters``.

### Tests / docs

- ``test_estimation.py``, ``test_property_invariants.py`` and
  ``tutorial_09_y_only_estimation.ipynb`` updated to import the new
  public names.

### Quality gates

- mypy clean, ruff check clean, ``ruff format --check`` clean.
- 189 unit tests + 1 slow + 54 nbval cells.
- Coverage 82.35 % (real-code), threshold 80 % met.

### Backlog

Closes engineering-audit Tier B (M1, M3, M4, M5, L3). Open in the
engineering audit: Tier C (architecture split A1, parallel
bootstrap P2, subprocess coverage T3). Other open items unchanged
(C.1 multidim, PyPI #2, MkDocs #4).

---

## [0.16.1] - 2026-05-07

Patch release closing the **Tier A** items of the second engineering
audit. No behavioural change ; pure tooling and test-suite cleanup.

### Changed

- **Mutualised test helpers in `prg/tests/conftest.py`** (audit M2):
  the ``simulate_xy(params, n, seed)`` helper and the
  ``well_conditioned_pmm`` fixture were duplicated in
  ``test_estimation.py`` and ``test_hypothesis_test.py``. Both are now
  defined once in ``conftest.py`` ; the ``well_conditioned_pmm``
  fixture sources its tuple from the public ``REFERENCE_MODELS``
  registry (single source of truth).
- **`_construct_or_skip` → `_try_construct` + inline narrowing**
  (audit L1): the helper in ``test_property_invariants.py`` returned
  ``ParamPMM`` via an awkward ``assume(False); raise`` pattern. It now
  returns ``ParamPMM | None`` and call sites inline
  ``assume(p is not None); assert p is not None`` — same shrinking
  behaviour, no dead-code branch.
- **`ruff format` applied** (audit L4): 33 source files reformatted
  for consistent style. Mostly splits one-line ``def get_a(self) ->
  float: return self._a`` accessors and aligns long signatures. CI
  now enforces the format via ``ruff format --check``.
- **`pyproject.toml` coverage configuration** (audits O1, T1):
  - Test files excluded from coverage measurement
    (``[tool.coverage.run] omit = ["prg/tests/*"]``) since they are
    the measurement instrument, not the code under measurement.
  - ``fail_under = 80`` added so a regression dropping coverage
    silently below 80 % fails CI. Current real-code coverage is 82 %
    — the 18-point gap is mostly the ``main()`` argparse wrappers in
    ``run_*.py`` which are exercised through subprocess and not
    visible to pytest-cov.
  - ``exclude_also`` covers ``TYPE_CHECKING``, ``NotImplementedError``
    and ``@abstractmethod`` defensive branches.

### Quality gates

- mypy clean, ruff check clean, ``ruff format --check`` clean.
- 189 unit tests + 1 slow + 54 nbval cells.
- Coverage 82.37 % (real-code), threshold 80 % met.

### Backlog

Closes audit Tier A items M2, L1, O1, T1, L4. Remaining: audit
Tier B (M1, M3, M4, L3 ≈ 3-4 h refactor), Tier C (architecture
split, P2 parallelisation), plus the unchanged C.1 multidim and
PyPI/MkDocs deferrals.

---

## [0.16.0] - 2026-05-07

Closes Tier C.4 of the scientific-content audit: a Hypothesis-based
property-test suite that draws random PMM tuples and verifies the
algebraic invariants which must hold for every constructible model.

### Added

- **`prg/tests/test_property_invariants.py`** — 12 Hypothesis
  property tests covering:
  - Constructibility ⇒ ``BBᵀ`` and ``Γ`` PD (eigenvalues > -1e-12).
  - ``B Bᵀ == BBᵀ`` to machine precision (Cholesky factorisation
    invariant exercised by every simulator call).
  - ``A Q₁ == Q₂`` (definition of ``A = Q₂ Q₁⁻¹``).
  - HMM closure: ``ParamPMM(a, b, ab², ab, ab).is_hmm()`` and
    its A matrix is rank-1.
  - ``check_th_pmm_hmm`` consistency (the returned PMM matches the
    input ; the returned HMM analogue satisfies ``is_hmm()``).
  - ``var_filter_generator`` yields finite, non-negative values for
    any constructible PMM.
  - Y-only NLL is invariant under the sign flip
    ``(b, d, e) → -(b, d, e)`` whenever both flipped and unflipped
    tuples are constructible — the identifiability symmetry from
    v0.14.0 (Tier B.3).
  - ``b = ±1`` and ``c = ±1`` are unconditionally rejected by the
    constructor.
- **`hypothesis>=6.0`** added to ``[dev]`` and ``[all]`` extras.

### Coverage

- **189 unit tests** (was 177 in v0.15.0; +12 property tests) plus
  the slow paper-reproduction test marked ``@pytest.mark.slow``.
- 54 nbval cells unchanged.
- mypy clean, ruff clean, **88%** coverage.

### Backlog

Closes Tier C.4. Open in Tier C: only **C.1** (multidimensional case
— a separate ``prg.multidim`` module) remains. Phase-4 deferrals
(PyPI publish, MkDocs) also remain.

---

## [0.15.0] - 2026-05-07

Closes Tier C.2, C.3, C.5 of the scientific-content audit: a public
``reference_models`` module, enriched bibliography in the LaTeX
companion, and four numerical-method nits (``solve`` over ``inv``,
``eigvalsh`` over ``eig``, Cholesky over ``sqrtm``, plus a slow
paper-reproduction regression test). User-facing API gains a small
public surface (``REFERENCE_MODELS``, ``ReferenceModel``,
``get_reference_model``); no breaking change.

### Added

- **`prg.classes.reference_models`** — public registry of canonical
  PMM tuples, each with a one-line ``rationale``. Five entries:
  ``showcase``, ``paper_section1``, ``strict_hmm``, ``moderate_pmm``,
  ``negative_b``. Replaces the in-test ``REFERENCE_TUPLES`` literal
  that was duplicated in ``prg/tests/conftest.py``. Exposes
  :class:`ReferenceModel` (frozen dataclass, ``.to_param_pmm()``)
  and :func:`get_reference_model`.
- **`prg/tests/test_reference_models.py`** — 8 tests covering the
  invariants of the registry (every entry constructible, names
  unique, ``strict_hmm`` actually HMM, ``KeyError`` lists valid names).
- **`prg/tests/test_paper_reproduction.py`** — `@pytest.mark.slow`
  regression test reproducing Table 1 of the paper at 5 000
  experiments (HMM=0.817, PMM=0.575, ±0.02). Fully runs in ~9 s on
  a laptop. Default ``pytest`` deselects it; run ``pytest -m slow``
  to execute.
- **Bibliography**: Lanchantin & Pieczynski (2005)
  *Unsupervised restoration of hidden nonstationary Markov chains
  using triplet Markov chains* (TMC extension), and Boyd, El Ghaoui,
  Feron, Balakrishnan (1994) *Linear Matrix Inequalities in System
  and Control Theory* (Lyapunov-equation reference). Cited from
  Introduction.tex and Section5.tex respectively.
- **`pyproject.toml`** registers the ``slow`` pytest marker.

### Changed (numerical nits)

- **`prg.classes.pmm_theoretical._compute_smoothing_lambda`** —
  ``np.linalg.solve(Λ, β)`` instead of ``np.linalg.inv(Λ) @ β``.
  Numerically more stable (LU factorisation instead of full inverse)
  and ~2× faster.
- **`prg.classes.param_pmm.check_cov_matrix`** — uses
  ``np.linalg.eigvalsh`` instead of the generic ``scipy.linalg.eig``,
  with an explicit symmetry pre-check. ``eigvalsh`` exploits symmetry
  for ~2× speed and removes the artificial real/complex check that
  was in place to filter spurious imaginary parts from the asymmetric
  solver.
- **`prg.classes.param_pmm.ParamPMM._set_a_bbt`** — Cholesky
  factorisation of ``BBᵀ`` instead of the symmetric matrix square
  root. The simulator only needs *any* factor whose self-product
  equals BBᵀ, so the standard Cholesky lower-triangular form is
  preferable: faster, numerically more stable, no fragile warning-
  catching needed. The previous ``sqrtm`` / ``disp=False`` filter
  warning entry is no longer needed and has been removed from
  ``pyproject.toml``.

### Test-suite changes

- ``test_theoretical_matches_numerical_filtering`` bumped from 600
  to 1 500 Monte-Carlo runs to absorb the seed-fingerprint shift
  caused by the Cholesky-vs-sqrtm change. The test now passes
  ``atol=0.10`` on all 5 reference tuples comfortably.
- ``test_propagates_constructor_error`` now uses ``monkeypatch`` to
  inject a known-non-PD tuple into ``_empirical_moments``, making
  the test's intent explicit and decoupled from the constructor's
  numerical leniency.

### Coverage

- **177 unit tests** (was 168 in v0.14.0; +8 reference_models +1
  slow paper reproduction) — slow test deselected by default.
- 54 nbval cells unchanged.
- mypy clean, ruff clean, **88%** coverage.

### Backlog moved forward

Closes Tier C.2 (bibliography), C.3 (numerical nits) and C.5
(reference_models). Open in Tier C: **C.1** (multidimensional case)
and **C.4** (Hypothesis property tests). Phase-4 deferrals (PyPI
publish, MkDocs) also remain.

---

## [0.14.0] - 2026-05-07

Closes Tier B.3 of the scientific-content audit: a Y-only ML
estimator that uses the **Kalman likelihood** (prediction-error
decomposition) — the realistic filtering scenario where the hidden
state $X$ is unobserved. With this release **all Tier A and Tier B
items are closed**.

### Added

- **`prg.classes.estimation.estimate_pmm_mle_y_only(y, ...)`** —
  estimate $(a, b, c, d, e)$ from observations $Y$ alone via direct
  optimisation of the marginal log-likelihood
  $\log p(Y_1^N \mid \theta) = \sum_n \log p(Y_n \mid Y_1^{n-1}, \theta)$.
  Each evaluation reuses one forward pass of the existing PMM filter
  (which already computes the prediction means $m_n^Y$ and variances
  $S_n^{YY}$). Post-processed sign convention $b \geq 0$ resolves the
  $(b, d, e) \mapsto -(b, d, e)$ identifiability symmetry.
- **`tutorial_09_y_only_estimation.ipynb`** — 10 cells: sanity check
  on simulated PMM, identifiability demonstration, variance-penalty
  comparison vs joint $(X, Y)$ MLE on 30 replicates, and an AR(2)
  application without access to $X$.
- **5 new tests** in `TestEstimatePmmMleYOnly` covering: marginal-Y
  recovery, sign convention, edge cases (1-D shape, length, constant
  series).

### Coverage

- **168 unit tests** (was 163 in v0.13.0; v0.13.0's CHANGELOG
  mistakenly claimed 170, typo).
- **54 nbval cells** (was 50, +4 tutorial 09).
- mypy clean, ruff clean.

### Backlog

Closes Tier B in full. Open: **Tier C** (multidimensional case,
extended bibliography, numerical-method nits, Hypothesis property
tests) and the two Phase-4 deferrals (PyPI publish, MkDocs).

---

## [0.13.0] - 2026-05-07

Tier B.1 + B.2 of the scientific-content audit: a Likelihood-Ratio
Test for HMM-vs-PMM and the formal Cauchy convergence proofs that
were marked as TODO in the LaTeX companion. Both items are
self-contained additions; nothing else changed in user-facing API.

### Added

- **`prg.classes.hypothesis_test`** — new module exposing:
  - `LRTResult` dataclass with the test statistic, p-value, both
    fitted models and their log-likelihoods.
  - `likelihood_ratio_test_hmm_vs_pmm(x, y)` — fits an unrestricted
    PMM and an HMM-constrained MLE (2 free params: a, b), returns
    the asymptotic chi^2(df=3) p-value (Wilks' theorem). Uses the
    same Gaussian-likelihood code path as `estimate_pmm_mle`.
  - `bootstrap_lrt_p_value(x, y, n_bootstrap=...)` — parametric
    bootstrap p-value, robust on short series (n < 200).
- **`tutorial_08_hypothesis_test.ipynb`** — 13 cells covering the
  test on PMM-simulated, HMM-simulated and AR(2) data, plus an
  empirical Wilks-theorem check (the histogram of K=100 LRT
  statistics under H0 matches chi^2(3) within Monte-Carlo noise).
- **`prg/tests/test_hypothesis_test.py`** — 7 tests covering both
  functions: rejection power on PMM data, Type-I error on HMM
  data, dataclass invariants, edge cases.
- **LaTeX companion §4 and §5: Cauchy convergence proofs.** Lifted
  the `\todowarn` flags that were sitting in `Section4.tex:5` and
  `Section5.tex:5,25`. Section 4 now shows
  (i) Sigma_n is bounded in [0,1], (ii) the Riccati recursion
  converges to the unique stable root in [0,1] under the standard
  observability assumption (Anderson-Moore 1979 ch. 4). Section 5
  proves the Lyapunov-equation convergence directly:
  D_k = A^k D_0 (A^t)^k -> 0 geometrically iff rho(A) < 1, which is
  exactly the PMM stability condition. The diagonalisation-of-A
  approach is also addressed (closed form available, but linear-
  system formulation is more natural for the manual calculation).
- **Bibliography** enriched with Anderson & Moore (1979) *Optimal
  Filtering* and Pieczynski (2003) *Pairwise Markov chains*.

### Coverage

- **170 unit tests** (was 156, +7 hypothesis test).
- **50 nbval cells** (was 44, +6 tutorial 08).
- mypy clean, ruff clean.

### Backlog

Closes Tier B.1 and B.2. Open: Tier B.3 (EM/Kalman for Y-only MLE)
remains and is the natural next release.

---

## [0.12.0] - 2026-05-07

Scientific-content release: closes the **Tier A** items of the scientific
audit (parameter estimation, paper-reproduction notebook, asymptotic
algorithm refactor, parametrised reference-tuple fixture, LaTeX↔code
notation glossary). The headline addition is a public estimation API,
which lifts the package from "validate the theory" to "apply the
method on real data".

### Added

- **`prg.classes.estimation`** — new module with two public estimators:
  - `estimate_pmm_from_moments(x, y) -> ParamPMM` — deterministic O(n)
    moment matching of the empirical lag-0/lag-1 covariances against
    Γ_PMM. Series are auto-standardised to mean 0 / variance 1.
  - `estimate_pmm_mle(x, y) -> (ParamPMM, OptimizeResult)` — maximum
    likelihood via `scipy.optimize.minimize`, initialised from the
    moment estimator. **Experimental**: assumes both X and Y observed
    (the Y-only Kalman/EM case is on the backlog).
- **`tutorial_00_reproduce_paper.ipynb`** — reproduces Table 1 of the
  IEEE CMCSI 2023 paper at the 1 000-experiment scale (HMM=0.813,
  PMM=0.569 vs paper 0.817 / 0.575 — within ±0.01). CLI command for
  the full 100 000-experiment reproduction documented inline.
- **`tutorial_07_parameter_estimation.ipynb`** — 13 cells covering
  sanity check on simulated PMM, error-vs-sample-size scan on a
  log-log plot, and a real-ish AR(2) example reusing Tutorial 05's
  dataset with a clean estimator API instead of hand-rolled moments.
- **`docs/notation.md`** — full glossary mapping LaTeX symbols (α, β,
  γ, Λ, …) of the paper and the LaTeX companion to the corresponding
  Python identifiers in `prg.classes.*`. Linked from the README's
  Tutorials section.
- **`prg/tests/conftest.py`: `REFERENCE_TUPLES`** — typed list of 5
  constructible (a,b,c,d,e) tuples (showcase, paper §1, strict HMM,
  moderate PMM, b<0 quadrant) plus a `reference_pmm` parametrised
  fixture. The cardinal `test_theoretical_matches_numerical_filtering`
  now runs against all 5 tuples; the failure message embeds the tuple
  name so a regression is easy to triage.
- **`prg/tests/test_estimation.py`** — 11 tests covering both
  estimators (recovery, propagation of constructor errors, strict-HMM
  case, edge cases on inputs).

### Changed

- **`TheoreticalMSE.compute_instant_mse_diff`** is now **O(n²)** instead
  of O(n³ log n). The constructor pre-computes a list of A^k matrices
  and the n×n Toeplitz `E[Y_i Y_j]` matrix once; the routine is then a
  per-column quadratic form `d.T @ YY @ d`. Numerically identical to
  machine precision (max relative diff ~3.8e-16); ~50× faster at
  n=500. `compute_gamma` re-uses the same `_a_powers` cache.
- **`docs/README.md`** — was broken (linked to a directory that no
  longer exists, prose in French) → rewritten in English with correct
  links to `PMCParametersAnalysis/`, `notation.md`, slides, and the
  bundled background PDFs.

### Coverage

- Total: **88 %** unchanged ; **156 unit tests** (was 141, +11
  estimation +4 parametrised theoretical), **44 nbval cells** (was 33,
  +6 tutorial 00 +6 tutorial 07).

### Backlog moved forward

Closes Tier A items 1–5 of the scientific audit. Open items: Tier B
(hypothesis test PMM-vs-HMM, Cauchy convergence proofs in LaTeX
§§4-5, EM/Kalman for Y-only MLE) and Tier C (multidimensional case,
extended bibliography).

---

## [0.11.0] - 2026-05-07

Polish release: closes the eight low-severity audit nits **L1–L8** and
fills the remaining coverage gaps on the small CLI/logging utilities.
No behavioural changes for end users; the only user-visible additions
are a `--filter` flag on `run_grid_analysis` and the disappearance of
an unused `verbose` keyword from `PMMPredictor1D.run`.

### Added

- **`run_grid_analysis --filter <name>`** (item **L1**) — exposes all
  eight `GridAnalysis` filters from the CLI (default: all). Names match
  the `GridAnalysis` method shorthands (`det_bbt_zero`, `det_gamma_zero`,
  `det_a_zero`, `det_lambda_zero`, `l1_or_l2_zero`,
  `constant_filtering_mse`, `zero_filtering_mse`,
  `non_one_prediction_mse`). The script extracts a public
  ``_run(grid, *, filters, threshold, tol)`` helper and an
  ``ALL_FILTERS`` tuple.
- **`prg/tests/test_cli_log.py`** — 12 tests covering
  `prg.utils.cli.add_cli_common_flags`, `prepare_session`, and the four
  `prg.utils.log` functions (`setup_logging`, `get_logger`,
  log-file routing, verbose clamping, idempotency, `prg.*` namespace
  remap).
- **`TestRunGridAnalysis`** in `test_run_helpers.py` — 3 tests for the
  new ``_run`` helper (all filters, single filter, unknown filter
  raises).

### Changed

- **`prg.utils.config.merge_cli_overrides` → `apply_cli_overrides`**
  (item **L5**). The new name reflects what the function does (mutates
  the session in place, returns ``None``); the old name stays as a
  thin backward-compat alias that wraps `apply_cli_overrides` and
  returns the session.
- **`prg.utils.parser`** (item **L8**) — replaced the dict-of-dicts
  option registry with a typed `@dataclass(frozen=True) CliOption`
  whose `.add_to(parser)` method handles the `store_true` vs `store`
  branch. `_OPTION_REGISTRY` is now `dict[str, CliOption]`.
- **`prg.classes.grid_analysis`** (item **L7**) — `get_pmm_models` and
  `get_parameter` now use `Sequence[tuple[int, _T]]` (with a
  `TypeVar`) instead of `list[tuple]`, so callers can pass any
  iterable of tuples.
- **`prg.classes.param_pmm.ParamPMMGenerator.__init__`** (item **L2**)
  — `param` is now `tuple[float, ...] | None = None`; the sentinel
  comparison ``param != (None, None, None, None, None)`` is replaced
  with ``param is not None``.
- **`prg.gui.main_window`** (item **L6**) — `get_tuple` returns the
  five spin-box values via explicit unpacking, no `# type: ignore`
  needed.
- **`prg.run_theoretical_error`** (item **L4**) — the `lzma/`
  output directory is now resolved against
  `session.output.repobase` instead of CWD, matching every other
  `run_*.py` script. The test that was already chdir-ing into
  `tmp_path` keeps passing without change.

### Removed

- **`PMMPredictor1D.run(verbose=...)`** keyword (item **L3**) — the
  parameter was unused (the only branch was `if verbose == 2`, which
  has been replaced with a logger-level guard
  ``if _LOGGER.isEnabledFor(logging.DEBUG)``). Two callers in
  `pmm_theoretical.run_one_experiment` updated.

### Coverage

- ``prg/utils/cli.py``: 54% → **100%**
- ``prg/utils/log.py``: 42% → **100%**
- ``prg/run_grid_analysis.py``: 0% → **52%** (the remaining 48% is
  the argparse/`main()` boilerplate, which `test_cli.py` exercises
  end-to-end via subprocess)
- **Total: 86% → 88%**, with 141 unit tests (was 126) + 33 nbval
  notebook cells.

---

## [0.10.0] - 2026-05-07

Closes audit item **M3** (mixed-case result-dict keys) and the
``run_*.py`` coverage gap. **Breaking** for anyone reading old lzma
artefacts directly — see *Migration* below.

### Changed (breaking)

- **All `pmm_theoretical.run_one_experiment` result-dict keys are now
  snake_case** (item **M3**). Previously a mix of PascalCase
  (``Gamma_PMM``, ``BBt_PMM``, ``A_PMM``, ``det_BBt_PMM``,
  ``PMM_eigvals_cov``, …) and snake_case (``tuple_param_pmm``,
  ``last_th_filter_pmm``, …). The new layout uses ``gamma_pmm``,
  ``bbt_pmm``, ``a_pmm``, ``det_bbt_pmm``, ``pmm_eigvals_gamma`` and so
  on. ``GridAnalysis`` filter methods updated; ``run_grid_analysis``
  CLI prints the new key names; tutorial 04 reads the new keys.

  *Migration:* if you have an lzma artefact produced before v0.10.0 and
  want to feed it to the v0.10.0 ``GridAnalysis``, transform the dict
  with a one-shot rename pass — ``Gamma_PMM`` → ``gamma_pmm`` etc.

### Added

- **`_run(session)` helpers** extracted from
  ``prg.run_simulator``, ``prg.run_filter``, ``prg.run_predictor`` and
  ``prg.run_theoretical_error``. Each takes a ready-made
  :class:`SessionConfig` and runs the business logic — no argparse, no
  subprocess. ``main()`` is now a thin wrapper that parses argv,
  prepares the session, and calls ``_run(session)``.
- **`prg/tests/test_run_helpers.py`** — 10 in-process tests covering
  the four ``_run`` helpers (happy path + error paths: invalid model,
  ``n_samples = 0``, negative ``start_predict_index``).

### Coverage

- ``prg/run_filter.py``: 0% → **81%**
- ``prg/run_predictor.py``: 0% → **85%**
- ``prg/run_simulator.py``: 0% → **75%**
- ``prg/run_theoretical_error.py``: 0% → **64%**
- **Total: 75% → 86%.**

---

## [0.9.0] - 2026-05-07

Polish release: closes audit items **H3**, **M1**, **M5**, **M6** plus
the long-standing plot-coverage gap.

### Added

- **`prg.utils.cli`** — new module factoring the CLI boilerplate that
  was duplicated across the five `run_*.py` scripts (item **M1**):
  - ``add_cli_common_flags(parser)`` attaches ``--config`` and
    ``--log-file`` to any argparse parser.
  - ``prepare_session(args, overrides)`` calls ``setup_logging``, loads
    the TOML config (or builds a default ``SessionConfig``), and
    applies the dotted-key overrides — returns the merged
    ``SessionConfig``. The four CLIs that consume a ``SessionConfig``
    (`run_simulator`, `run_filter`, `run_predictor`,
    `run_theoretical_error`) now share these helpers; ~15 lines × 4
    files of boilerplate gone.
- **`PMMSimulator1D(seed=...)`** keyword (item **M5**) — constructor
  no longer auto-seeds in ``__init__``. The RNG is materialised
  lazily on first use, or explicitly when ``seed`` is given. The
  ``PMMSimulator1D(...).set_seed(k)`` pattern that the test suite and
  the CLI rely on no longer wastes 128 bits of OS entropy per
  construction. ``get_seed()`` keeps its contract by auto-generating
  on the first call.
- **`prg/tests/test_plot.py`** — 9 headless tests for ``PlotManager``
  driving every public method into ``tmp_path`` and asserting a PNG
  ≥ 1 KB lands on disk. Coverage on ``prg/utils/plot.py`` jumps from
  **16 % → 97 %**.
- **3 new tests** for ``PMMSimulator1D`` lazy seeding (explicit
  ``seed=`` kwarg, deterministic ``set_seed`` after construction,
  ``get_seed`` auto-generation).
- **`pytest.warns(UserWarning, match="pickle")` regression test** on
  ``GridAnalysis.from_lzma``.

### Changed

- **`PlotPanel._reset_axes(*axes)` accepts axes to clear** (item
  **M6**). With no arguments it falls back to the legacy "clear all
  three" behaviour; passing one or two axes leaves the others
  untouched. ``render_theoretical`` now resets only the bottom axis,
  preserving any X-trajectory or filter-MSE drawn by an earlier
  numerical run.
- **`GridAnalysis.from_lzma`** and **`ParamPMMGenerator`** issue a
  ``UserWarning`` whenever they call ``pickle.load`` (item **H3**),
  with the file path embedded so the unsafe load is auditable. The
  docstrings carry a matching ``.. warning::`` block.

### Internal

- ``GridAnalysis`` and ``ParamPMMGenerator`` share a single warning
  template (``_PICKLE_WARNING`` / ``_PARAM_PICKLE_WARNING``). A
  ``_load_pickle_with_warning`` helper centralises the open + warn +
  load + close pattern in ``param_pmm.py``.

---

## [0.8.0] - 2026-05-07

Audit follow-through: closes item **H1** (GUI Monte-Carlo blocking the
Qt event loop).

### Added

- **`prg.gui.main_window.MonteCarloWorker`** — :class:`QObject` that runs
  the Monte-Carlo loop on a worker :class:`QThread`, emitting
  ``progress(int)`` after each completed experiment, ``finished(NumericalResult)``
  on success, and ``error(str)`` on cancellation or failure. The two
  outcomes are mutually exclusive.
- **`prg.gui.main_window.NumericalResult`** — dataclass payload of
  ``finished`` (PMM/HMM mean MSE arrays, X/̂X trajectories, theoretical
  overlay, n_exp, mean MSEs).
- **`RunGroup` progress widgets** — `QProgressBar` and *Cancel* button,
  hidden by default; revealed/reset by `RunGroup.begin_progress(total)`,
  hidden again by `RunGroup.end_progress()`. The Run / Load / Save
  buttons are disabled while a job is in flight via
  `RunGroup.set_running(True)`.
- **5 new tests in `prg/tests/test_gui.py`** covering: synchronous
  worker-run signal sequence (progress 1..n_exp, then finished, no
  error); cancellation before run emits `error("cancelled by user")` on
  the first iteration; `RunGroup.begin_progress` sets the bar range;
  `RunGroup.set_running(True)` disables the four action buttons; the
  progress widgets stay hidden until a job is launched.

### Changed

- **`MainWindow.on_numerical` no longer blocks the Qt event loop.** The
  Monte-Carlo loop is moved off the GUI thread into a
  :class:`MonteCarloWorker` running on a :class:`QThread`. Progress is
  reported live (one count per experiment); the *Cancel* button stops
  the loop at the next iteration boundary; the Run / Load / Save
  buttons are disabled while the job is in flight.
- **`MainWindow.on_cancel`** — new slot that calls `worker.cancel()`
  and updates the status bar.
- **`PlotPanel.render_numerical`** signature changed from individual
  arrays to a single `NumericalResult`. The arrays it consumes are now
  the worker's emitted payload.

---

## [0.7.0] - 2026-05-07

Audit follow-through: addresses items **H2**, **M2**, **M7** and the
notebook-coverage gap from the 2026-05-07 internal audit.

### Added

- **`PMMFilter1D.filter_observations(y_array)`** (item **H2**) — feeds an
  externally-supplied ``Y`` trajectory through the closed-form filter and
  returns ``(e_filter, var_filter, S_array)`` arrays. Bypasses the
  internal simulator entirely, so a
  ``PMMFilter1D(simul_params=None, params, n).filter_observations(y)``
  call now works for filtering real data. Tutorial 05's ad-hoc
  ``hand_filter`` is replaced by this canonical entry point.
- **`FilterLimitQuadratic` dataclass** (item **M7**) replacing the
  positional 6-tuple previously stored at ``result["filter_limit_pmm"]``.
  Attributes: ``o, p, q, delta, l1, l2``. ``GridAnalysis.models_with_l1_or_l2_zero``
  reads ``.l1`` / ``.l2`` (with a fallback to the legacy tuple layout for
  older lzma artefacts).
- **6 helpers extracted from `pmm_theoretical.run_one_experiment`** (item **M2**):
  ``_basic_param_summary``, ``_collect_spectral_data``,
  ``_compute_filter_quadratic``, ``_compute_smoothing_lambda``,
  ``_peak_detection``, ``_sigma_equality_flags``, ``_plot_th_results``.
  The orchestrator now reads as a 30-line assembly (was 185 lines).
- **`pytest --nbval-lax --current-env notebooks/`** added to the
  `test` job in `.github/workflows/ci.yml`. Executes the 33 cells across
  the 6 tutorials on every push/PR (~25 s on the Linux runners).
- **`nbval >= 0.10`** and **`ipykernel >= 6.0`** added to the `[dev]` and
  `[all]` extras.
- **14 new tests** (now 99/99 green) covering `filter_observations`
  parity with `filter_generator`, the new helper functions in
  `pmm_theoretical`, and the simulator-required guard rails.
- **Tutorial 05 + 06** — these tutorials were merged from the `Unreleased`
  bucket into v0.7.0 (initially landed earlier as `f79ed2d` and `6f87dcb`
  but never tagged):
  * `notebooks/tutorial_05_real_data.ipynb` — applies PMM/HMM to an AR(2)
    state with a *delayed* observation $Y_n = (1-\theta)X_n + \theta
    X_{n-1} + \eta_n$. The $\theta>0$ mixing pushes the empirical
    covariances off the HMM constraint $d = e = ab$, $c = ab^2$, so the
    PMM picks up real lag-1 information ($\sim$8% MSE gain on the test
    seed). Documents the recipe for any mean-0 / unit-variance series.
  * `notebooks/tutorial_06_algebraic_boundaries.ipynb` — explores where
    the PMM-valid region ends. Numerical $b$-sweep shows the boundary
    where $BB^\top$ becomes singular; sympy then factors
    $\det \Lambda$ into three clean linear conditions on
    $(a, b, c, d, e)$: $\det A = 1$ (volume-preserving) and the symmetric
    quadrics $(1 \pm a)(1 \pm c) = (b \pm d)(b \pm e)$. Replaces the
    legacy Annexe 2 / Section 5 sympy scripts under
    `archive/legacy_scripts/`.
- **`sympy>=1.12`** added to the `[dev]` and `[all]` extras (used by the
  symbolic part of tutorial 06; not imported anywhere in the package
  source).

### Fixed

- **`test_theoretical_matches_numerical_filtering` is now deterministic.**
  The previous version relied on `secrets.randbits(128)` seeds inside
  `PMMFilter1D.run_one_experiment`, which made the chi-square estimator at
  $n=0$ stray outside the `atol=0.15` envelope on unlucky CI runs (Python
  3.11 leg of the v0.6.0 push). The test now drives the matched filter
  directly with seeds $0, 1, \dots, n_{\text{runs}}-1$ and tightens
  `atol` to 0.10.

### Internal

- The internal observation-update step is centralised in
  `PMMFilter1D._apply_observation`, shared between `filter_generator`
  and `filter_observations` so the recursion can no longer drift out of
  sync.

---

## [0.6.0] - 2026-05-07

### Added

- **PyQt6 GUI** (`prg/gui/`, `pmmforecast-gui` entry point,
  `python -m prg.gui`). Single-window MVP with five spin boxes for
  $(a, b, c, d, e)$, run knobs (`n_samples`, `start_predict_index`,
  `n_exp`), four buttons (Theoretical / Numerical / Load TOML / Save
  TOML) and an embedded matplotlib canvas with three stacked axes
  (X trajectory, mean filter+predict MSE, theoretical MSE overlay).
  TOML round-trip wired to `prg.utils.SessionConfig`.
- **`[gui]` optional dependency group** (`PyQt6 >= 6.6`) and an
  **`[all]`** convenience group bundling `[dev] + [gui]`.
- **`prg/tests/test_gui.py`** — seven smoke tests using the
  off-screen Qt platform plugin: param-group round-trip, run-group
  defaults from `SessionConfig`, plot-panel construction, main window
  builds, theoretical-button click on a valid model, status update
  on an invalid model. All skip cleanly when `[gui]` is not
  installed.
- **`notebooks/tutorial_03_prediction_asymptote.ipynb`** — paper
  Section 6 walkthrough: build $\Lambda$ from the $\alpha_i$ coeffs,
  solve $\Lambda\,\Sigma_\infty = \beta$ in closed form, verify the
  Lyapunov residual is at machine precision, confirm convergence at
  rate $\rho(A)^{2k}$.
- **`notebooks/tutorial_04_grid_scan.ipynb`** — runs a $3^5$ grid
  scan in-memory, feeds the result dict to `GridAnalysis`, demonstrates
  the cohort filters and scatter-plots the predict-MSE asymptote vs
  $\det BB^\top$ and $\rho(A)$.
- **`prg/tests/test_grid_analysis.py`** — 8 cases for the in-memory
  path and the `GridAnalysis.from_lzma` round-trip.

### Changed

- **`GridAnalysis` constructor now takes a results `dict` directly.**
  The on-disk path is exposed as the new classmethod
  `GridAnalysis.from_lzma(root, grid_samples, n_samples, start_predict_index)`.
  Notebooks can analyse a scan without the pickle/lzma round-trip; the
  `prg.run_grid_analysis` CLI calls `from_lzma`. Adds `__len__`.
- **CI `test` and `typecheck` jobs install `.[all]`** (was `.[dev]`)
  so the GUI surface is exercised on every push. The `test` job sets
  `QT_QPA_PLATFORM=offscreen` and apt-installs the runtime Qt libs
  (`libegl1`, `libgl1`, `libxkbcommon0`, `libdbus-1-3`, `libfontconfig1`)
  on the Ubuntu runners.

---

## [0.5.0] - 2026-05-07

Static-typing pass: every public surface in ``prg/`` is annotated, mypy
runs clean, and a blocking GitHub job enforces it on every push and PR.

### Added

- **mypy** as a dev dependency, configured in
  ``[tool.mypy]`` with the *balanced* preset
  (``check_untyped_defs``, ``disallow_untyped_defs``,
  ``disallow_incomplete_defs``, ``no_implicit_optional``,
  ``warn_redundant_casts``, ``warn_unused_ignores``, ``strict_equality``).
  External libraries without stubs (scipy, matplotlib, rich, tomli,
  tomli_w) are silenced via per-module overrides; tests keep
  ``disallow_untyped_defs = false`` so pytest fixtures type-check.
- **`typecheck` job in `.github/workflows/ci.yml`** running ``mypy``
  on every push / PR, **blocking** any further CI step on regression.

### Changed

- Public API of ``prg/classes/`` now carries explicit return type
  annotations (`Iterator[np.ndarray]` for the generators,
  `tuple[float, np.ndarray, np.ndarray]` for the predictor's
  ``run`` and friends, etc.) — the package's intended shapes are now
  visible to IDE autocompletion.
- ``GridAnalysis.get_pmm_models`` / ``get_parameter`` accept
  ``Sequence[tuple[int, Any]]`` (covariant) so callers can pass the
  ``list[tuple[int, float]]`` that the various ``models_with_*``
  filters return without the variance-vs-invariance trap.
- ``PMMFilter1D.{generate_new_seed, set_seed, filter_generator}`` go
  through a new private helper ``_require_simulator()``: the
  optional ``simul_params=None`` path raises a clear
  ``RuntimeError`` instead of an ``AttributeError`` from the inner
  attribute access.
- ``run_theoretical_error.py`` renamed reused ``futures`` /
  ``fut`` / ``params`` variables to ``check_futures`` /
  ``check_fut`` / ``run_futures`` / ``run_fut`` / ``pmm_h`` so
  mypy sees the right type at each loop, and tightened the
  ``check_th_pmm_hmm`` ``None`` narrowing.

### Notes

- ``Any`` is retained as the parameter type for matplotlib axes
  (``Axes`` is not in the public stubs) and for objects coming back
  from scipy (whose stubs are partial). The honest description.

---

## [0.4.0] - 2026-05-06

Robustness pass: centralised logging, custom exception hierarchy, TOML
session configs, and numerical hardening of every recursion.

### Added

- **`prg.utils.exceptions`** — `PMMError` base class with four typed
  subclasses (`ParamPMMError`, `NumericError`, `ConvergenceError`,
  `ConfigError`). Inherit from canonical builtins (`ValueError`,
  `FloatingPointError`, `RuntimeError`) so existing handlers keep working.
- **`prg.utils.log`** — `setup_logging(verbose, log_file)` and
  `get_logger(name)`. The package logger ships with a `NullHandler` at
  import time so library users see nothing until a CLI opts in. Verbose
  mapping: `0=WARNING`, `1=INFO`, `2=DEBUG`. `RichHandler` is used for
  the console; an optional file handler is added when `--log-file` is
  given.
- **`prg.utils.config`** — TOML *session* configs. Five typed dataclasses
  (`ModelConfig`, `SimulationConfig`, `PredictorConfig`,
  `TheoreticalConfig`, `OutputConfig`) make up `SessionConfig`. Helpers
  `load_session`, `save_session`, `merge_cli_overrides`. Sections and keys
  are validated against the dataclass field set; unknown ones raise
  `ConfigError`. Reads via `tomllib` (with `tomli` backport on
  Python 3.10) and writes via `tomli-w`.
- **`--config session.toml`** flag on every CLI; argparse flags still
  override the file values. `--log-file` plumbs the optional file handler.
- **`prg/tests/test_exceptions.py`** + **`prg/tests/test_config.py`** —
  hierarchy round-trip tests, TOML save/load, error coverage on missing
  files / unknown sections / unknown keys / malformed TOML / bad override
  paths.

### Changed

- **`ParamPMM` is now strict.** The constructor raises `ParamPMMError`
  with an informative message when the tuple is degenerate (`b == ±1`,
  `c == ±1`, non-PD `Gamma` / `BBt`, singular `Q_1`, `sqrtm` residual >
  EPS). `is_valid()` is kept for backwards compatibility but always
  returns `True` on a successfully constructed instance.
- **`check_th_pmm_hmm`** and **`check_num_pmm_hmm`** now `try/except`
  + log at `WARNING` instead of letting exceptions bubble up — the grid
  scan stays unaffected.
- **All `print` calls in package code routed through the logger.** CLIs
  emit `INFO` for progress and `WARNING` for skipped tuples; per-step
  diagnostics live at `DEBUG` (visible with `--verbose 2`).
- **`prg.utils` `__init__`** re-exports the new symbols so
  ``from prg.utils import setup_logging, ParamPMMError, …`` works.

### Fixed (numerical hardening)

- **NaN/Inf checks** in `PMMSimulator1D.simulate_generator`,
  `PMMFilter1D.var_filter_generator` / `filter_generator`, and
  `PMMPredictor1D.var_predict_generator` / `predict_generator` —
  any non-finite value raises `NumericError` with the offending step
  index (instead of silently propagating).
- **lstsq/pinv fallback** in `ParamPMM._set_a_bbt`: when
  `scipy.linalg.inv(Q_1)` raises a `LinAlgError` or `LinAlgWarning`,
  we fall back to `pinv` and log at `WARNING` rather than rejecting the
  model outright.
- **Degeneracy warnings** at construction time:
  `det(BBt) < 1e-12`, `cond(A) > 1e8` (skipped for HMMs since their `A`
  is rank-1 by construction), `|eig(A)|_max > 0.99` (slow mixing).
- **Convergence checks** in `PMMFilter1D.run`: filter variance
  monotonicity past the warm-up region, and overshoot of the marginal
  variance `1.0`. Both log a `WARNING` (no exception); the underlying
  recursion keeps running so a single ill-conditioned point does not
  abort a Monte-Carlo sweep.
- **Seed and final-MSE logging** at `DEBUG` in
  `pmm_filter.run_one_experiment` and `pmm_predictor.run_one_experiment`,
  so a `--verbose 2` log captures everything needed to replay a run.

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
