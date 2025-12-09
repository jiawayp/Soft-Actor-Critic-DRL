import math

from neural_network import mlp
import torch
import torch.nn as nn

# -------------------------------------------
# Q Network (Critic) -   ma (s, a) -----> Q
# -------------------------------------------


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size):
        super().__init__()
        self.net = mlp([state_dim + action_dim, hidden_size, hidden_size, 1])

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        q = self.net(x)
        return q


# ---------------------------------------
# Gaussian Policy with Tanh Squash
# ----------------------------------------
LOG_STD_MIN = -20
LOG_STD_MAX = 2

class GaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size, action_range=1.0):
        super().__init__()
        self.net = mlp([state_dim, hidden_size, hidden_size], activation=nn.ReLU, output_activation=nn.ReLU)
        self.mean_layer = nn.Linear(hidden_size, action_dim)
        self.log_std_layer = nn.Linear(hidden_size, action_dim)
        self.action_range = action_range

    def forward(self, state):
        h = self.net(state)
        mean = self.mean_layer(h)
        log_std = self.log_std_layer(h)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        return mean, std, log_std

    def sample(self, state, deterministic=False, epsilon=1e-6):
        """
        :param state:
        :param deterministic:
        :param epsilon:
        :return: action(in original env scale), log_prob (corrected for tahn), pre-squash action (u)
        """
        mean, std, log_std = self.forward(state)
        if deterministic:
            U = mean
        else:
            normal = torch.distributions.Normal(mean, std)
            U = normal.rsample() # reparameterization trick

        # apply tanh squash
        a = torch.tanh(U)
        action = a * self.action_range

        # Log prob correction for Tanh (change of variable)
        if deterministic:
            log_prob = None
        # lob_prob of U under Guassian
        else:
            # log_prob_u = (-0.5 * ((U - mean) / (std + 1e-12)) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(dim=-1)
            log_prob_u = normal.log_prob(U).sum(dim=1)
            # Correction: sum log(1 - tanh(U)^2
            # log_det_jacobian = torch.log(1 - a * a + epsilon).sum(dim=-1)
            log_prob = log_prob_u - torch.sum(torch.log(1 - a.pow(2) + epsilon), dim=1)
        return action, log_prob, U, mean




