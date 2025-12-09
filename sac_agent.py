import numpy as np
import torch
from q_and_actor_network import QNetwork, GaussianPolicy
from copy import deepcopy
from torch.optim import Adam
import torch.nn.functional as F

GPU = True
device_idx = 0
if GPU:
    device_in = torch.device("cuda:" + str(device_idx) if torch.cuda.is_available() else "cpu")
else:
    device_in = torch.device("cpu")
print(f"Cuda: {device_in}")


class SACAgent:
    def __init__(self, state_dim, action_dim, action_range=1.0, hidden_size=256, lr=3e-4, gamma=0.99,
                 tau=0.005, device=device_in, target_entropy=None):
        self.device = device_in
        self.action_dim = action_dim
        self.action_range = action_range
        self.gamma = gamma
        self.tau = tau

        # Networks
        self.q1 = QNetwork(state_dim, action_dim, hidden_size).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim, hidden_size).to(self.device)
        self.policy_net = GaussianPolicy(state_dim, action_dim, hidden_size, action_range).to(self.device)
        self.q1_target = deepcopy(self.q1).to(self.device)
        self.q2_target = deepcopy(self.q2).to(self.device)

        # Optimizers

        self.q1_optimizer = Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = Adam(self.q2.parameters(), lr=lr)
        self.policy_optimizer = Adam(self.policy_net.parameters(), lr=lr)

        # Automatic entropy tuning (alpha)
        if target_entropy is None:
            # target_entropy = -action_dim * 1.0
            target_entropy = -action_dim
        self.target_entropy = target_entropy
        # log_alpha for stability
        # self.log_alpha = torch.tensor(np.log(0.1), requires_grad=True, device=self.device)
        self.log_alpha = torch.nn.Parameter(torch.tensor(np.log(0.1), device=self.device))
        self.alpha_opt = Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def selection_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action, _, _, _ = self.policy_net.sample(state, deterministic)
        return action.squeeze(0).detach().cpu().numpy()

    def update(self, replay_buffer, batch_size=256):
        transitions = replay_buffer.sample(batch_size)
        # state = torch.FloatTensor(np.array(transitions.state)).to(self.device)
        state = torch.tensor(transitions.state, dtype=torch.float32, device=self.device)
        action = torch.FloatTensor(np.array(transitions.action)).to(self.device)
        reward = torch.FloatTensor(np.array(transitions.reward)).unsqueeze(1).to(self.device)
        next_state = torch.FloatTensor(np.array(transitions.next_state)).to(self.device)
        done = torch.FloatTensor(np.array(transitions.done)).unsqueeze(1).to(self.device)

        # -------------------------------
        # Compute target Q value
        # ------------------------------

        with torch.no_grad():
            next_action, next_logpi, _, _ = self.policy_net.sample(next_state)
            # Q targets use min of two targets
            q1_next = self.q1_target(next_state, next_action)
            q2_next = self.q2_target(next_state, next_action)
            q_next = torch.min(q1_next, q2_next)  # .unsqueeze(1)
            # target: r + gamma * (q_next - alpha * log_pi)
            if next_logpi is None:
                next_logpi = torch.zeros(q_next.shape[0], device=self.device)
                next_logpi = next_logpi.unsqueeze(1)
            else:
                next_logpi = next_logpi.unsqueeze(1)
            q_target = reward + (1.0 - done) * self.gamma * (q_next - self.alpha * next_logpi)
            # --------------------------
            # Update Q-networks
            # ---------------------------
        q1_pred = self.q1(state, action)  # .unsqueeze(1)
        q2_pred = self.q2(state, action)  # .unsqueeze(1)
        q1_loss = F.mse_loss(q1_pred, q_target)
        q2_loss = F.mse_loss(q2_pred, q_target)

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        # ------------------
        # update Policy
        # -------------------

        new_action, log_pi, _, _ = self.policy_net.sample(state)
        if log_pi is None:
            log_pi = torch.zeros(state.size(0), device=self.device)
        q1_new = self.q1(state, new_action)  # .unsqueeze(1)
        q2_new = self.q2(state, new_action)  # .unsqueeze(1)
        q_new = torch.min(q1_new, q2_new).squeeze(1)
        policy_loss = (self.alpha.detach() * log_pi - q_new).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        alpha_loss = (self.log_alpha * (-log_pi - self.target_entropy).detach()).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # ---------------------------
        # Soft update target networks
        # ----------------------------
        with torch.no_grad():
            for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        q1_val = float(q1_loss.detach().cpu().item())
        q2_val = float(q2_loss.detach().cpu().item())
        policy_loss_val = float(policy_loss.detach().cpu().item())\
            if isinstance(policy_loss, torch.Tensor) else float(policy_loss)
        alpha_loss_val = float(alpha_loss.detach().cpu().item()) \
            if isinstance(alpha_loss, torch.Tensor) else float(
            alpha_loss)
        return {
            'q1_loss': q1_val,
            'q2_loss': q2_val,
            'policy_loss': policy_loss_val,
            'alpha_loss': alpha_loss_val,
            'alpha_value': self.alpha.item()
        }

    def save_model(self, path):
        torch.save(self.q1.state_dict(), path + '_q1')
        torch.save(self.q2.state_dict(), path + '_q2')
        torch.save(self.policy_net.state_dict(), path + '_policy')

    def load_model(self, path):
        self.q1.load_state_dict(torch.load(path + '_q1'))
        self.q2.load_state_dict(torch.load(path + '_q2'))
        self.policy_net.load_state_dict(torch.load(path + '_policy'))

        self.q1.eval()
        self.q2.eval()
        self.policy_net.eval()
