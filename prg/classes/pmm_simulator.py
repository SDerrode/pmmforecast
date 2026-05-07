"""Stochastic simulator for a 1D Pairwise Markov Model."""

from __future__ import annotations

import secrets
from collections.abc import Iterator

import numpy as np

from prg.classes.param_pmm import ParamPMM
from prg.utils.exceptions import NumericError
from prg.utils.log import get_logger

_LOGGER = get_logger(__name__)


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
        """Yield ``n_samples`` consecutive 2-vectors ``(x_n, y_n)``.

        Raises :class:`NumericError` if the AR-style recursion produces a
        NaN/Inf — diagnostic for severely ill-conditioned models.
        """
        _LOGGER.debug(
            "PMMSimulator1D: seed=%d, n_samples=%d", self._seed, self.n_samples,
        )
        z_n = self._rng.multivariate_normal(
            self.simul_params.get_mu_0(),
            self.simul_params.get_gamma_0(),
            1,
            check_valid="warn",
        )[0]
        if not np.all(np.isfinite(z_n)):
            raise NumericError(f"non-finite initial sample z_0={z_n.tolist()}")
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
            if not np.all(np.isfinite(z_n)):
                raise NumericError(
                    f"non-finite simulated sample z_{n}={z_n.tolist()}"
                )
            yield z_n
