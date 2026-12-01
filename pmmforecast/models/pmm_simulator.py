"""Stochastic simulator for a 1D Pairwise Markov Model."""

from __future__ import annotations

import secrets
from collections.abc import Iterator

import numpy as np

from pmmforecast.models.param_pmm import ParamPMM
from pmmforecast.utils.exceptions import NumericError
from pmmforecast.utils.log import get_logger

_LOGGER = get_logger(__name__)


class PMMSimulator1D:
    """Generate samples from a 1D PMM with zero mean and unit variance.

    Parameters
    ----------
    simul_params
        Five-tuple-built model that drives the simulation.
    n_samples
        Length of the trajectory.
    seed
        Optional deterministic seed. When ``None`` (default) the RNG is
        seeded *lazily* on first use — this avoids burning OS entropy on
        ``__init__`` for the typical pattern
        ``PMMSimulator1D(...).set_seed(k)``.

    Notes
    -----
    Lazy seeding (added in v0.9.0) means ``get_seed()`` triggers the
    auto-seed if no seed has been set yet, so the contract that
    ``get_seed()`` always returns an ``int`` is preserved.
    """

    def __init__(
        self,
        simul_params: ParamPMM,
        n_samples: int,
        seed: int | None = None,
    ) -> None:
        self.simul_params = simul_params
        self.n_samples = n_samples
        # Both initialised lazily — see _ensure_rng. With seed=None the
        # PMMSimulator1D(...).set_seed(k) pattern that the test suite and
        # the CLI rely on no longer wastes 128 bits of OS entropy per
        # construction.
        self._seed: int | None = None
        self._rng: np.random.Generator | None = None
        if seed is not None:
            self.set_seed(seed)

    # ------------------------------------------------------------------ seeding

    def _ensure_rng(self) -> None:
        """Auto-seed the RNG on first use if no seed was supplied."""
        if self._rng is None:
            self.generate_new_seed()

    def get_seed(self) -> int:
        """Return the current seed, auto-generating one if necessary."""
        self._ensure_rng()
        assert self._seed is not None  # set by _ensure_rng
        return self._seed

    def set_seed(self, seed: int) -> None:
        self._seed = seed
        self._rng = np.random.default_rng(seed)

    def generate_new_seed(self) -> int:
        self.set_seed(secrets.randbits(128))
        assert self._seed is not None
        return self._seed

    # ------------------------------------------------------------------ sampling

    def simulate_generator(self) -> Iterator[np.ndarray]:
        """Yield ``n_samples`` consecutive 2-vectors ``(x_n, y_n)``.

        Raises :class:`NumericError` if the AR-style recursion produces a
        NaN/Inf — diagnostic for severely ill-conditioned models.
        """
        self._ensure_rng()
        assert self._rng is not None
        _LOGGER.debug(
            "PMMSimulator1D: seed=%d, n_samples=%d",
            self._seed,
            self.n_samples,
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
                raise NumericError(f"non-finite simulated sample z_{n}={z_n.tolist()}")
            yield z_n
