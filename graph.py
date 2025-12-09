import matplotlib
# matplotlib.use("TKAgg")
import matplotlib.pyplot as plt
from IPython.display import clear_output
matplotlib.use("Agg")


plt.ion()
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

# Reward plot
(line_reward, ) = ax1.plot([], [], label="Eval Reward", color="blue")
ax1.set_ylabel("Reward")
ax1.set_xlabel("Steps")
ax1.set_title("Evaluation Reward")
ax1.legend()
# Losses
(line_q1, ) = ax2.plot([], [], label="Q loss 1", color="red")
(line_q2, ) = ax2.plot([], [], label="Q loss 2", color="purple")
ax2.set_ylabel("Loss")
ax2.set_xlabel("Steps")
ax2.set_title("Q losses")
ax2.legend()

(policy_line, ) = ax3.plot([], [], label="Policy Loss", color="green")
ax3.set_ylabel("Loss")
ax3.set_xlabel("Steps")
ax3.set_title("Policy Evaluation")
ax3.legend()
(alpha_line, ) = ax4.plot([], [], label="Alpha", color="yellow")
ax4.set_ylabel("Loss")
ax4.set_xlabel("Steps")
ax4.set_title("Alpha Evaluation")
ax4.legend()
fig.canvas.draw_idle()
fig.show()


def live_plot(rewards, q1_loss, q2_loss, policy_loss, alpha):
    line_reward.set_data(range(len(rewards)), rewards)
    # update losses curve
    line_q1.set_data(range(len(q1_loss)), q1_loss)
    line_q2.set_data(range(len(q2_loss)), q2_loss)
    policy_line.set_data(range(len(policy_loss)), policy_loss)
    alpha_line.set_data(range(len(alpha)), alpha)
    for ax in [ax1, ax2, ax3, ax4]:
        ax.relim()
        ax.autoscale_view()
    fig.canvas.flush_events()
    plt.pause(0.01)


def save_final_graph(filename="training_graph.png"):
    """
    Saves current figure to PNG at the end of training.
    """
    print(f"Saving training graph to: {filename}")
    # Disable interactive mode to avoid freeze while saving
    plt.ioff()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.ion()