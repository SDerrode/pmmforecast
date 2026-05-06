"""Stochastic simulator for a 1D Pairwise Markov Model."""

from __future__ import annotations

import secrets
from collections.abc import Iterator

import numpy as np

from prg.classes.param_pmm import ParamPMM


class PMMSimulator1D:
    """Generate samples from a 1D PMM with zero mean and unit variance."""

    def __init__(self, simul_params: ParamPMM, n_samples: int) -> None:
        self.simul_params = simul_params
        self.n_samples = n_samples
        self.generate_new_seed()

    # ------------------------------------------------------------------ seeding

    def get_seed(self) -> int:
        return self._seed

    def set_seed(self, seed: int) -> None:
        self._seed = seed
        self._rng = np.random.default_rng(self._seed)

    def generate_new_seed(self) -> int:
        self.set_seed(secrets.randbits(128))
        return self._seed

    # ------------------------------------------------------------------ sampling

    def simulate_generator(self) -> Iterator[np.ndarray]:
        """Yield ``n_samples`` consecutive 2-vectors ``(x_n, y_n)``."""
        z_n = self._rng.multivariate_normal(
            self.simul_params.get_mu_0(),
            self.simul_params.get_gamma_0(),
            1,
            check_valid="warn",
        )[0]
        yield z_n

        a_matrix = self.simul_params.get_a_matrix()
        b_matrix = self.simul_params.get_b_matrix()
        noise = self._rng.multivariate_normal(
            self.simul_params.get_mu_noise(),
            self.simul_params.get_gamma_noise(),
            self.n_samples,
            check_valid="warn",
        )
        for n in range(1, self.n_samples):
            z_n = a_matrix.dot(z_n) + b_matrix.dot(noise[n])
            yield z_n
