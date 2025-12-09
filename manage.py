# sac.py
import argparse
from main_file import train, evaluate_policy
from sac_agent import SACAgent
from utils import DEFAULTS

# -------------------------------
# Argument Parsing
# ------------------------------



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='Humanoid-v5')
    parser.add_argument('--total-timesteps', type=int, default=int(2e6))
    parser.add_argument('--eval-interval', type=int, default=5000)
    parser.add_argument('--eval-episodes', type=int, default=5)
    parser.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    parser.add_argument('--gamma', type=float, default=DEFAULTS['gamma'])
    parser.add_argument('--tau', type=float, default=DEFAULTS['tau'])
    parser.add_argument('--buffer-size', type=int, default=DEFAULTS['buffer_size'])
    parser.add_argument('--batch-size', type=int, default=DEFAULTS['batch_size'])
    parser.add_argument('--hidden-size', type=int, default=DEFAULTS['hidden_size'])
    parser.add_argument('--gradient-steps-per-env-step', type=int, default=DEFAULTS['gradient_steps_per_step'])
    parser.add_argument('--init-random-steps', type=int, default=DEFAULTS['init_random_steps'])
    parser.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    parser.add_argument('--device', type=str, default=DEFAULTS['device'])
    parser.add_argument('--entropy-target-scale', type=float, default=DEFAULTS['entropy_target_scale'])
    parser.add_argument('--target-entropy', type=float, default=None,
                        help='If provided, overrides automatic default target entropy')
    parser.add_argument('--eval_episodes', type=int, default=5)
    args = parser.parse_args()

    # map to names used in train
    args.lr = args.lr
    args.gamma = args.gamma
    args.tau = args.tau
    args.buffer_size = args.buffer_size
    args.hidden_size = args.hidden_size
    args.gradient_steps_per_env_step = args.gradient_steps_per_env_step
    args.init_random_steps = args.init_random_steps
    args.seed = args.seed
    args.device = args.device
    args.entropy_target_scale = args.entropy_target_scale
    args.target_entropy = args.target_entropy
    args.total_timesteps = args.total_timesteps
    args.eval_interval = args.eval_interval
    args.eval_episodes = args.eval_episodes
    return args


# ---------------------
# Run
# --------------------

if __name__ == '__main__':
    args = parse_args()
    print("Starting SAC with args:", args)
    train(args)