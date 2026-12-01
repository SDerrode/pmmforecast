# Documentation

This directory hosts the auxiliary material for `pmmforecast`.

## Reference paper

> Marc Escudier, Ikram Abdelkefi, Clément Fernandes, Wojciech Pieczynski.
> **Forecasting with Pairwise Gaussian Markov Models**.
> 8th IEEE Int. Conf. on Mathematics and Computers in Sciences and Industry
> (CMCSI 23), Oct. 2023, Athens, Greece.
> [`mcsi2023.pdf`](./mcsi2023.pdf).

## Companion report — `PMCParametersAnalysis/`

A LaTeX report covering the detailed calculations behind the paper's
filtering, prediction and asymptotic-MSE equations, plus algebraic
characterisation of the PMM-valid region.
[`PMCParametersAnalysis/PMCParametersAnalysis.pdf`](./PMCParametersAnalysis/PMCParametersAnalysis.pdf).

## Notation glossary

[`notation.md`](./notation.md) maps the LaTeX symbols (α, β, γ, Λ, …) to
the corresponding Python identifiers in `pmmforecast.classes.*`.

## Slides

Talk-style summaries — see [`Slides/Prediction_PMM_V3.pdf`](./Slides/Prediction_PMM_V3.pdf)
for the most recent version.

## External references bundled here

- [`Stochastic_process.pdf`](./Stochastic_process.pdf) — broader stochastic-
  process background.
- [`matrixcookbook.pdf`](./matrixcookbook.pdf) — Petersen & Pedersen's
  *Matrix Cookbook*, useful for the matrix calculus in the LaTeX report.
