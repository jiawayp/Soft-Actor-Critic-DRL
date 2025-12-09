# main_file.py
import os
import gymnasium as gym
import numpy as np
import torch
from tqdm import trange
from graph import live_plot, save_final_graph  # keep as you had it if exists
from utils import set_seed
from sac_agent import SACAgent
from replay_buffer import ReplayBuffer
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter("runs/Humanoid-v5")

model_path = './model/sac_v2_Humanoid-v5'
os.makedirs(os.path.dirname(model_path), exist_ok=True)

def evaluate_policy(agent, env_name, device, eval_episodes=5, max_episode_steps=None, deterministic=True):
    eval_env = gym.make(env_name)
    returns = []
    for ep in range(eval_episodes):
        obs, _ = eval_env.reset()
        s = obs
        done = False
        total_r = 0.0
        steps = 0
        while not done:
            a = agent.selection_action(s, deterministic=deterministic)
            step_out = eval_env.step(a)
            if len(step_out) == 5:
                next_s, r, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                next_s, r, done, _, _ = step_out
            total_r += r
            s = next_s
            steps += 1
            if max_episode_steps and steps >= max_episode_steps:
                break
        returns.append(total_r)
    eval_env.close()
    return np.mean(returns), np.std(returns)

def train(args):
    set_seed(args.seed)
    env = gym.make(args.env)
    obs, _ = env.reset()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_high = float(env.action_space.high[0])
    # try to get spec max steps
    max_episode_steps = None
    if hasattr(env, 'spec') and env.spec is not None:
        max_episode_steps = getattr(env.spec, 'max_episode_steps', None)

    agent = SACAgent(
        state_dim, action_dim, action_range=action_high, hidden_size=args.hidden_size,
        lr=args.lr, gamma=args.gamma, tau=args.tau, device=torch.device(args.device),
        target_entropy=args.target_entropy if args.target_entropy is not None
        else -action_dim * args.entropy_target_scale
    )

    replay_buffer = ReplayBuffer(args.buffer_size)
    total_steps = 0
    eval_steps, eval_rewards = [], []
    policy_losses, q1_losses, q2_losses, alphas = [], [], [], []

    # Pre-fill replay buffer using random policy
    state, _ = env.reset()
    while len(replay_buffer) < args.init_random_steps:
        a = env.action_space.sample()
        step_out = env.step(a)
        if len(step_out) == 5:
            next_s, r, terminated, truncated, _ = step_out
            done = terminated or truncated
        else:
            next_s, r, done, _, _ = step_out
        replay_buffer.push(state, a, r, next_s, float(done))
        if done:
            state, _ = env.reset()
        else:
            state = next_s
        total_steps += 1

    state, _ = env.reset()
    pbar = trange(args.total_timesteps, desc='SAC', unit='step')
    next_eval = args.eval_interval

    # helper for stable averaging
    def avg_last(values, n=100):
        return float(np.mean(values[-n:])) if len(values) > 0 else 0.0

    for t in pbar:
        total_steps += 1
        action = agent.selection_action(state, deterministic=False)
        step_out = env.step(action)
        if len(step_out) == 5:
            next_state, reward, terminated, truncated, _ = step_out
            done = terminated or truncated
        else:
            next_state, reward, done, _, _ = step_out

        replay_buffer.push(state, action, reward, next_state, float(done))
        if done:
            state, _ = env.reset()
        else:
            state = next_state

        # Update SAC networks
        if len(replay_buffer) >= args.batch_size:
            for _ in range(args.gradient_steps_per_env_step):
                info = agent.update(replay_buffer, batch_size=args.batch_size)
                q1_losses.append(info["q1_loss"])
                q2_losses.append(info["q2_loss"])
                policy_losses.append(info["policy_loss"])
                alphas.append(info.get('alpha_value'))

        # Use recent averages for monitoring
        av1_q1 = avg_last(q1_losses, n=100)
        av2_q2 = avg_last(q2_losses, n=100)
        avg_policy = avg_last(policy_losses, n=100)
        avg_alpha = avg_last(alphas, n=100)

        # Evaluate periodically
        if total_steps >= next_eval:
            mean_r, std_r = evaluate_policy(agent, args.env, args.device,
                                            eval_episodes=args.eval_episodes,
                                            max_episode_steps=max_episode_steps)
            eval_steps.append(total_steps)
            eval_rewards.append(mean_r)
            writer.add_scalar("Eval/Reward", mean_r, total_steps)
            writer.add_scalar("Eval/Reward_STD", std_r, total_steps)

            writer.add_scalar("Loss/Q1", av1_q1, total_steps)
            writer.add_scalar("Loss/Q2", av2_q2, total_steps)
            writer.add_scalar("Loss/Policy", avg_policy, total_steps)
            writer.add_scalar("Entropy/Alpha", avg_alpha, total_steps)
            # if len(eval_rewards) % 10 == 0:
            #     live_plot(eval_rewards, q1_losses, q2_losses, policy_losses, alphas)
            print(f"\n[Eval] steps={total_steps} | mean_reward={mean_r:.1f} | std={std_r:.1f} | alpha={avg_alpha:.4f} | q1={av1_q1:.4f} | q2={av2_q2:.4f} | policy={avg_policy:.4f}")
            agent.save_model(model_path)
            next_eval += args.eval_interval

        if total_steps >= args.total_timesteps:
            break

    env.close()
    agent.save_model(model_path)
    np.savez("training_metrics.npz", steps=eval_steps, reward=eval_rewards, q1=q1_losses, q2=q2_losses,
             policy=policy_losses, alphas=alphas)
    # save_final_graph("training_graph.png")
    writer.close()
    print("Training Complete")
    return agent
