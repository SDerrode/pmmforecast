"""Bayesian filter for a 1D Pairwise Markov Model."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from prg.classes.param_pmm import ParamPMM
from prg.classes.pmm_simulator import PMMSimulator1D


class PMMFilter1D:
    """Online Bayesian filter for a 1D PMM with zero mean and unit variance.

    The filter operates on data simulated by an internal :class:`PMMSimulator1D`
    that owns the random source. Pass ``simul_params=None`` when only the
    deterministic variance recursion (:meth:`var_filter_generator`) is needed.
    """

    def __init__(
        self,
        simul_params: ParamPMM | None,
        filter_params: ParamPMM,
        n_samples: int,
    ) -> None:
        self.filter_params = filter_params
        self.simul_params = simul_params
        self.n_samples = n_samples
        self._simulator = PMMSimulator1D(simul_params, n_samples) if simul_params is not None else None

    # ------------------------------------------------------------------ seeding

    def generate_new_seed(self) -> int:
        return self._simulator.generate_new_seed()

    def set_seed(self, seed: int) -> None:
        self._simulator.set_seed(seed)

    # ------------------------------------------------------------------ recursions

    def var_filter_generator(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield ``(Var[X_n | Y_1^n], S_n)`` for n = 0, ..., n_samples-1."""
        alpha_1 = self.filter_params.get_alpha_1()
        alpha_3 = self.filter_params.get_alpha_3()
        a13_outer = np.array(
            [
                [alpha_1 * alpha_1, alpha_1 * alpha_3],
                [alpha_1 * alpha_3, alpha_3 * alpha_3],
            ]
        )
        bbt = self.filter_params.get_bbt()
        var_filter = np.nan
        for n in range(0, self.n_samples):
            if n == 0:
                s_n = self.filter_params.get_gamma_0()
            else:
                s_n = var_filter * a13_outer + bbt
            var_filter = s_n[0, 0] - s_n[0, 1] ** 2 / s_n[1, 1]
            yield var_filter, s_n

    def filter_generator(self) -> Iterator[tuple[float, float, float, float, np.ndarray]]:
        """Yield ``(x_n, y_n, E[X_n | Y_1^n], Var[X_n | Y_1^n], S_n)`` per step."""
        a_row_xy = self.filter_params.get_a_row_xy()
        a_row_uv = self.filter_params.get_a_row_uv()
        # bbt = self.filter_params.get_bbt()  # accessed via get_bbt() if needed

        sim_gen = self._simulator.simulate_generator()
        var_gen = self.var_filter_generator()

        e_filter = np.nan
        y_n = np.nan
        for n in range(0, self.n_samples):
            if n == 0:
                m = self.filter_params.get_mu_0()
            else:
                m = a_row_xy * e_filter + a_row_uv * y_n
            x_n, y_n = next(sim_gen)
            var_filter, s_n = next(var_gen)
            e_filter = s_n[0, 1] / s_n[1, 1] * (y_n - m[1]) + m[0]
            yield x_n, y_n, e_filter, var_filter, s_n

    def run(self) -> np.ndarray:
        """Run one full pass and return the per-step filtering MSE."""
        gen = self.filter_generator()
        tab = np.array([list(t[0:4]) for t in gen])
        return np.square(tab[:, 2] - tab[:, 0])


def run_one_experiment(
    pmm_params: ParamPMM,
    hmm_params: ParamPMM,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter the same simulated trajectory with PMM and HMM parameters."""
    hmm_filter = PMMFilter1D(pmm_params, hmm_params, n_samples)
    seed = hmm_filter.generate_new_seed()
    hmm_mse_instant = hmm_filter.run()

    pmm_filter = PMMFilter1D(pmm_params, pmm_params, n_samples)
    pmm_filter.set_seed(seed)
    pmm_mse_instant = pmm_filter.run()

    return pmm_mse_instant, hmm_mse_instant
