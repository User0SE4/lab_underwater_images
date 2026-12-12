"""Small helpers used everywhere: read the config, fix the random seeds."""
import random

import numpy as np
import yaml


def load_config(config_path):
    """Read the YAML config file and return it as a Python dictionary."""
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)
    return config


def set_seed(seed):
    """Fix all random generators, so that every run gives the same result."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # torch is not needed for the data steps