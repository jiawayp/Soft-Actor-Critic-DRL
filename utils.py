import os.path
import random
from collections import deque, namedtuple
import numpy as np
import torch

# ------------------------
# Utilities and Hyperparams
# ------------------------

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

DEFAULTS = {
    'lr': 3e-4,
    'gamma': 0.99,
    'tau': 0.005,
    'buffer_size': int(3e6),
    'batch_size': 256,
    'hidden_size': 256,
    'policy_update_interval': 1,
    'target_update_interval': 1,
    'gradient_steps_per_step': 1,
    'init_random_steps': 10000,
    'entropy_target_scale': 1.0,
    'seed': 0,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}



