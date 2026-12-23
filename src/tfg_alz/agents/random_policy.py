from __future__ import annotations

import numpy as np


class RandomMaskAwarePolicy:

    def __init__(self, n_actions: int, seed: int | None = None) -> None:
        self.n_actions = int(n_actions)
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, action_mask: np.ndarray) -> int:
        """Return one valid action chosen uniformly from `action_mask == True`.

        `obs` is accepted for API symmetry with learned agents but ignored.
        """
        valid = np.flatnonzero(action_mask)
        if valid.size == 0:
            raise RuntimeError(
                "No valid actions available (action_mask is all-False). "
                "This indicates a bug in the environment's masking logic."
            )
        return int(self.rng.choice(valid))

    def reset(self, seed: int | None = None) -> None:
        """Reset the policy's RNG to a known seed (useful between eval runs)."""
        self.rng = np.random.default_rng(seed)
