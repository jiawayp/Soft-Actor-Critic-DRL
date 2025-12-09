import gymnasium as gym
import torch
import numpy as np

from sac_agent import SACAgent
from main_file import evaluate_policy

def test_model(model_path, env_name="Hopper-v5", device="cuda", render=False):
    if render:
        env = gym.make(env_name, render_mode="human")
    else:
        env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_high = env.action_space.high[0]

    agent = SACAgent(
        state_dim=state_dim, action_dim=action_dim, action_range=action_high, hidden_size=256,
        lr=3e-4, gamma=0.99, tau=0.005, device=device, target_entropy=None
    )
    agent.load_model(model_path)
    if render:
        for eps in range(100):

            state, _ = env.reset()
            done = False
            total_reward = 0
            while not done:
                action = agent.selection_action(state, deterministic=True)
                action = np.array(action, dtype=np.float32)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = next_state
            print(f"[Render] Total Reward: {total_reward:.2f}")
    else:
        mean_r, std = evaluate_policy(agent, env_name, device)
        print(f"Evalution + reward = {mean_r:.2f} +- {std:.2f}")
    env.close()

if __name__ == "__main__":
    test_model("model/sac_v2", render=True)