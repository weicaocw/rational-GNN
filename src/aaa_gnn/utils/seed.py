"""Global seeding (§6: all randomness in this project goes through here)."""

import random

import numpy as np
import torch


def set_seed(seed: int = 0) -> None:
    """Seed Python's, NumPy's and PyTorch's global RNGs.

    Parameters
    ----------
    seed:
        The seed shared by all three RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
