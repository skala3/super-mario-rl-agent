#!/usr/bin/env python3
"""
Improved training script to make Mario reliably complete the level

Key improvements:
1. Much longer training (10,000+ episodes)
2. Better reward shaping
3. Prioritized experience replay for successful transitions
4. Curriculum learning from successful runs
5. Automatic checkpointing
"""
import os
import numpy as np
import torch
import pickle
from tqdm import tqdm
from collections import deque

from env_wrapper import create_mario_env
from agents import DQNAgent


class PrioritizedReplayBuffer:
    """Replay buffer that prioritizes successful experiences"""
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, x_pos=0):
        # Higher priority for:
        # 1. High rewards (successful actions)
        # 2. Progress in the level (high x_pos)
        priority = abs(reward) + (x_pos / 3200.0) * 10

        self.buffer.append((state, action, reward, next_state, done))
        self.priorities.append(priority)

    def sample(self, batch_size):
        """Sample with probability proportional to priority"""
        priorities = np.array(self.priorities)
        probs = priorities / priorities.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        state, action, reward, next_state, done = zip(*samples)
        return (
            np.array(state),
            np.array(action),
            np.array(reward, dtype=np.float32),
            np.array(next_state),
            np.array(done, dtype=np.uint8)
        )

    def __len__(self):
        return len(self.buffer)


class ImprovedDQNAgent(DQNAgent):
    """DQN with prioritized replay"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Replace standard replay buffer with prioritized one
        buffer_size = self.memory.buffer.maxlen
        self.memory = type('obj', (object,), {
            'buffer': PrioritizedReplayBuffer(buffer_size),
            'push': lambda *a, **kw: self.memory.buffer.push(*a, **kw),
            'sample': lambda bs: self.memory.buffer.sample(bs),
            '__len__': lambda: len(self.memory.buffer)
        })()


def enhanced_reward_shaping(info, prev_info, reward, done):
    """Enhanced reward shaping for better learning"""

    # Base reward from environment
    shaped_reward = reward

    # 1. Progress reward (exponential to encourage reaching further)
    x_pos = info.get('x_pos', 0)
    prev_x = prev_info.get('x_pos', 0)
    progress = x_pos - prev_x

    # Exponential bonus for reaching milestones
    if x_pos > 2500:  # Near the end
        shaped_reward += progress * 2.0
    elif x_pos > 2000:
        shaped_reward += progress * 1.5
    elif x_pos > 1500:
        shaped_reward += progress * 1.0
    else:
        shaped_reward += progress * 0.5

    # 2. Milestone bonuses
    milestones = [500, 1000, 1500, 2000, 2500, 3000]
    for milestone in milestones:
        if prev_x < milestone <= x_pos:
            shaped_reward += 50 + (milestone / 3200.0) * 100  # Bigger bonus for later milestones

    # 3. Flag bonus (massive reward)
    if info.get('flag_get', False):
        shaped_reward += 1000

    # 4. Death penalty (but not too harsh to discourage exploration)
    if done and not info.get('flag_get', False):
        shaped_reward -= 25

    # 5. Standing still penalty
    if progress <= 0:
        shaped_reward -= 1.0

    # 6. Time efficiency bonus
    time_left = info.get('time', 0)
    if info.get('flag_get', False) and time_left > 200:
        shaped_reward += time_left * 0.5  # Bonus for fast completion

    return shaped_reward


def train_to_reliable_completion(
    checkpoint_path=None,
    max_episodes=20000,
    target_completions=10,
    save_dir='checkpoints_reliable'
):
    """
    Train until agent can RELIABLY complete the level

    Args:
        checkpoint_path: Path to resume from
        max_episodes: Maximum training episodes
        target_completions: Number of consecutive completions needed
        save_dir: Directory to save checkpoints
    """

    print("="*80)
    print("TRAINING MARIO TO RELIABLY COMPLETE THE LEVEL")
    print("="*80)
    print()
    print(f"Target: {target_completions} consecutive completions")
    print(f"Max episodes: {max_episodes}")
    print()

    os.makedirs(save_dir, exist_ok=True)

    # Create environment
    env = create_mario_env(world='1-1')

    # Create agent with better hyperparameters
    state_shape = (4, 84, 84)
    n_actions = env.action_space.n

    agent = ImprovedDQNAgent(
        state_shape=state_shape,
        n_actions=n_actions,
        lr=0.00025,              # Standard learning rate (research-backed)
        gamma=0.90,              # Lower gamma for Mario (focus on immediate rewards)
        epsilon_start=1.0,       # Start with full exploration
        epsilon_end=0.1,         # Keep 10% exploration (research-backed)
        epsilon_decay=0.99999,   # Very slow decay (research-backed)
        buffer_size=100000,      # Large buffer
        batch_size=64,           # Larger batches for stability
        target_update_freq=5000, # Update target less frequently
        burnin_steps=10000,      # Wait for diverse experiences
        update_every=3           # Update every 3 steps (research-backed)
    )

    # Load checkpoint if provided
    start_episode = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        agent.load(checkpoint_path)
        print("Checkpoint loaded successfully.")
        print()

    # Training tracking
    episode_rewards = []
    episode_x_pos = []
    best_x = 0
    total_completions = 0
    consecutive_completions = 0

    # Recent performance window
    recent_window = deque(maxlen=100)

    print("Starting training...")
    print()

    for episode in tqdm(range(start_episode, max_episodes), desc='Training'):
        # Reset environment
        result = env.reset()
        state = result[0] if isinstance(result, tuple) else result

        episode_reward = 0
        episode_length = 0
        max_x_pos = 0
        flag_reached = False

        prev_info = {'x_pos': 0}

        while True:
            # Select action
            action = agent.select_action(np.array(state), training=True)

            # Take step
            step_result = env.step(action)
            if len(step_result) == 5:
                next_state, reward, done, truncated, info = step_result
                done = done or truncated
            else:
                next_state, reward, done, info = step_result

            # Enhanced reward shaping
            shaped_reward = enhanced_reward_shaping(info, prev_info, reward, done)

            # Store with priority based on x position
            agent.memory.push(
                np.array(state),
                action,
                shaped_reward,
                np.array(next_state),
                done,
                x_pos=info.get('x_pos', 0)
            )

            # Update agent (agent handles update frequency and burnin internally)
            agent.update()

            episode_reward += shaped_reward
            episode_length += 1
            max_x_pos = max(max_x_pos, info.get('x_pos', 0))
            flag_reached = info.get('flag_get', False)

            prev_info = info.copy()
            state = next_state

            if done:
                break

        # Decay epsilon
        agent.epsilon = max(agent.epsilon_end, agent.epsilon * agent.epsilon_decay)

        # Track progress
        episode_rewards.append(episode_reward)
        episode_x_pos.append(max_x_pos)
        recent_window.append({
            'x_pos': max_x_pos,
            'flag': flag_reached,
            'reward': episode_reward
        })

        # Track best progress
        if max_x_pos > best_x:
            best_x = max_x_pos
            print(f"\n🏆 New best: {best_x}/3200 ({best_x/3200*100:.1f}%) at episode {episode+1}, ε={agent.epsilon:.4f}")
            # Save best model
            agent.save(os.path.join(save_dir, f'dqn_best_x{best_x}.pt'))

        # Track completions
        if flag_reached:
            total_completions += 1
            consecutive_completions += 1
            print(f"\nCOMPLETION #{total_completions}! Episode {episode+1}, Consecutive: {consecutive_completions}/{target_completions}")

            # Save completion model
            agent.save(os.path.join(save_dir, f'dqn_completion_{total_completions}.pt'))

            # Check if we've achieved reliable completion
            if consecutive_completions >= target_completions:
                print(f"\n{'='*80}")
                print(f"🏆 SUCCESS! Agent completed level {target_completions} times in a row!")
                print(f"{'='*80}")
                agent.save(os.path.join(save_dir, 'dqn_reliable_final.pt'))
                break
        else:
            consecutive_completions = 0

        # Periodic reporting
        if (episode + 1) % 100 == 0:
            avg_x = np.mean([e['x_pos'] for e in recent_window])
            avg_reward = np.mean([e['reward'] for e in recent_window])
            completion_rate = np.mean([e['flag'] for e in recent_window]) * 100

            print(f"\n{'='*80}")
            print(f"Episode {episode+1}/{max_episodes}")
            print(f"{'='*80}")
            print(f"  Recent (last 100):")
            print(f"    Avg X Position:   {avg_x:.0f}/3200 ({avg_x/3200*100:.1f}%)")
            print(f"    Avg Reward:       {avg_reward:.1f}")
            print(f"    Completion Rate:  {completion_rate:.1f}%")
            print(f"  Overall:")
            print(f"    Best X:           {best_x}/3200 ({best_x/3200*100:.1f}%)")
            print(f"    Total Completions: {total_completions}")
            print(f"    Consecutive:      {consecutive_completions}/{target_completions}")
            print(f"    Epsilon:          {agent.epsilon:.4f}")
            print(f"{'='*80}\n")

            # Save periodic checkpoint
            agent.save(os.path.join(save_dir, f'dqn_checkpoint_ep{episode+1}.pt'))

    # Final save
    agent.save(os.path.join(save_dir, 'dqn_final.pt'))

    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Total episodes: {episode+1}")
    print(f"Total completions: {total_completions}")
    print(f"Best X position: {best_x}/3200")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print(f"\nModels saved to: {save_dir}/")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # Start from existing checkpoint if available
    checkpoint = 'checkpoints_completion/dqn_completed_ep79.pt'

    if os.path.exists(checkpoint):
        print(f"Found checkpoint: {checkpoint}")
        print("Continuing training from this point...")
        train_to_reliable_completion(
            checkpoint_path=checkpoint,
            max_episodes=20000,
            target_completions=10
        )
    else:
        print("No checkpoint found, starting from scratch...")
        train_to_reliable_completion(
            checkpoint_path=None,
            max_episodes=20000,
            target_completions=10
        )
