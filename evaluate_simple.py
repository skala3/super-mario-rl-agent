#!/usr/bin/env python3
"""
Simple evaluation script for trained Mario agent
Doesn't require the full agents module
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
from env_wrapper import create_mario_env


class DQNNetwork(nn.Module):
    """Convolutional Neural Network for DQN"""
    def __init__(self, input_shape, n_actions):
        super(DQNNetwork, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        # Calculate output size of convolutional layers
        conv_out_size = self._get_conv_out(input_shape)

        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def _get_conv_out(self, shape):
        o = self.conv(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def forward(self, x):
        conv_out = self.conv(x).view(x.size()[0], -1)
        return self.fc(conv_out)


def evaluate_agent(checkpoint_path, num_episodes=5, epsilon=0.0):
    """
    Load a trained agent and evaluate its performance

    Args:
        checkpoint_path: Path to the model checkpoint
        num_episodes: Number of episodes to run
        epsilon: Exploration rate (0.0 for greedy, 0.1 for some randomness)
    """
    # Create environment
    env = create_mario_env()

    # Get environment details
    state_shape = (4, 84, 84)  # Frame stack, height, width
    n_actions = env.action_space.n
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Create network
    policy_net = DQNNetwork(state_shape, n_actions).to(device)

    # Load trained model
    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Handle different checkpoint formats
    if 'policy_net_state_dict' in checkpoint:
        policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
    elif 'policy_net' in checkpoint:
        policy_net.load_state_dict(checkpoint['policy_net'])
    else:
        policy_net.load_state_dict(checkpoint)

    policy_net.eval()  # Set to evaluation mode
    print("Model loaded successfully")
    print(f"Device: {device}")
    print()

    print(f"Evaluating agent for {num_episodes} episodes...\n")

    results = []
    for episode in range(num_episodes):
        # Handle reset returning tuple or just state
        result = env.reset()
        state = result[0] if isinstance(result, tuple) else result

        total_reward = 0
        max_x = 0
        steps = 0
        done = False
        info = {}

        while not done:
            # Select action (with optional exploration)
            if np.random.random() < epsilon:
                action = np.random.randint(0, n_actions)
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0).to(device)
                    q_values = policy_net(state_tensor)
                    action = q_values.max(1)[1].item()

            # Take action - handle both 4 and 5 return values
            step_result = env.step(action)
            if len(step_result) == 5:
                next_state, reward, done, truncated, info = step_result
                done = done or truncated
            else:
                next_state, reward, done, info = step_result

            total_reward += reward
            max_x = max(max_x, info.get('x_pos', 0))
            steps += 1

            state = next_state

            if steps > 5000:  # Safety limit
                break

        flag_get = info.get('flag_get', False)
        success = "COMPLETED" if flag_get else "Failed"

        print(f"Episode {episode + 1}:")
        print(f"  Status: {success}")
        print(f"  Max X Position: {max_x} / 3161 ({max_x/3161*100:.1f}%)")
        print(f"  Total Reward: {total_reward:.0f}")
        print(f"  Steps: {steps}")
        print()

        results.append({
            'episode': episode + 1,
            'completed': flag_get,
            'max_x': max_x,
            'reward': total_reward,
            'steps': steps
        })

    env.close()

    # Summary
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    completions = sum(1 for r in results if r['completed'])
    avg_x = np.mean([r['max_x'] for r in results])
    avg_reward = np.mean([r['reward'] for r in results])
    avg_steps = np.mean([r['steps'] for r in results])

    print(f"Completion Rate: {completions}/{num_episodes} ({completions/num_episodes*100:.0f}%)")
    print(f"Average X Position: {avg_x:.0f} / 3161 ({avg_x/3161*100:.1f}%)")
    print(f"Average Reward: {avg_reward:.0f}")
    print(f"Average Steps: {avg_steps:.0f}")
    print()

    if completions > 0:
        print("SUCCESS: The agent can complete the level!")
    elif avg_x > 2000:
        print("The agent gets pretty far but needs more training")
    else:
        print("The agent still needs significant training")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate trained Mario agent')
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints_fixed/dqn_final.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--episodes', type=int, default=5,
                        help='Number of episodes to evaluate')
    parser.add_argument('--epsilon', type=float, default=0.0,
                        help='Exploration rate (0.0-1.0, default 0.0 for greedy)')

    args = parser.parse_args()

    evaluate_agent(args.checkpoint, args.episodes, args.epsilon)
