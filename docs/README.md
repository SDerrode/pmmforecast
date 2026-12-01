# Documentation

This directory hosts the auxiliary material for `pmmforecast`.

## Reference paper

> Marc Escudier, Ikram Abdelkefi, Clément Fernandes, Wojciech Pieczynski.
> **Forecasting with Pairwise Gaussian Markov Models**.
> 8th IEEE Int. Conf. on Mathematics and Computers in Sciences and Industry
> (CMCSI 23), Oct. 2023, Athens, Greece.
> [DOI 10.1109/MCSI60294.2023.00009](https://doi.org/10.1109/MCSI60294.2023.00009)
> · [HAL hal-04450999](https://hal.science/hal-04450999v1)
> · [arXiv 2402.07532](https://arxiv.org/abs/2402.07532).

## Companion report — `PMCParametersAnalysis/`

A LaTeX report covering the detailed calculations behind the paper's
filtering, prediction and asymptotic-MSE equations, plus algebraic
characterisation of the PMM-valid region.
[`PMCParametersAnalysis/PMCParametersAnalysis.pdf`](./PMCParametersAnalysis/PMCParametersAnalysis.pdf).

## Notation glossary

[`notation.md`](./notation.md) maps the LaTeX symbols (α, β, γ, Λ, …) to
the corresponding Python identifiers in `pmmforecast.classes.*`.

## External reference

- K. B. Petersen and M. S. Pedersen, *The Matrix Cookbook* — useful for the
  matrix calculus in the LaTeX report.
