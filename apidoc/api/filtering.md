# Filtering and forecasting

The Bayesian filter, which also handles missing observations (`NaN` in $Y$:
prediction without update), its full-state output, and the predictor used in
the paper's simulations.

## Filter

::: pmmforecast.inference.pmm_filter.PMMFilter1D

::: pmmforecast.inference.pmm_filter.FilterState

## Predictor

::: pmmforecast.inference.pmm_predictor.PMMPredictor1D

::: pmmforecast.inference.pmm_predictor.check_num_pmm_hmm

## Monte-Carlo experiments

::: pmmforecast.inference.pmm_filter.run_one_experiment

::: pmmforecast.inference.pmm_predictor.run_one_experiment
