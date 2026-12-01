# Parameter estimation

Three estimators: moment matching and joint maximum likelihood when both $X$
and $Y$ are observed, and maximum likelihood from $Y$ alone through the Kalman
likelihood. From $Y$ alone the tuple is only identifiable up to a
two-dimensional class (same $(c, \operatorname{tr}A, \det A)$): only the
forecasts of $Y$ are meaningful.

## Estimators

::: pmmforecast.inference.estimation.estimate_pmm_from_moments

::: pmmforecast.inference.estimation.estimate_pmm_mle

::: pmmforecast.inference.estimation.estimate_pmm_mle_y_only

## Likelihoods

::: pmmforecast.inference.estimation.neg_log_likelihood_xy

::: pmmforecast.inference.estimation.neg_log_likelihood_y_only

## Uncertainty and model selection

::: pmmforecast.inference.estimation.compute_standard_errors

::: pmmforecast.inference.estimation.confidence_intervals

::: pmmforecast.inference.estimation.aic_bic

## Helpers

::: pmmforecast.inference.estimation.standardise

::: pmmforecast.inference.estimation.empirical_moments
