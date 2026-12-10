import random

import numpy as np
import torch


def seed_random_generators(seed: int) -> None:
    """Seed the random generators used by agents and metrics in this process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
