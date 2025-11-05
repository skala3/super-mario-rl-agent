#!/usr/bin/env python3
"""
Optimized training script with research-backed hyperparameters

Key improvements based on successful Mario RL implementations:
1. Gamma = 0.90 (focus on immediate rewards)
2. Epsilon decay = 0.99999 (slow exploration decay)
3. Epsilon end = 0.1 (maintain 10% exploration)
4. Double DQN (prevents Q-value overestimation)
5. SmoothL1Loss (better gradient stability)
6. Burnin period = 10,000 steps (diverse initial experiences)
7. Update every 3 steps (more stable learning)
"""
import os
import numpy as np
import torch
from tqdm import tqdm
from collections import deque
import json
from datetime import datetime

from env_wrapper import create_mario_env
from agents import DQNAgent


def train_mario(
    checkpoint_path=None,
    max_episodes=10000,
    save_dir='checkpoints_fixed',
    log_dir='logs_fixed'
):
    """
    Train Mario with optimized hyperparameters

    Args:
        checkpoint_path: Path to resume from (optional)
        max_episodes: Maximum training episodes
        save_dir: Directory to save checkpoints
        log_dir: Directory to save logs
    """

    print("="*80)
    print("MARIO RL - OPTIMIZED TRAINING WITH RESEARCH-BACKED HYPERPARAMETERS")
    print("="*80)
    print()
    print("Key improvements:")
    print("  ✓ Gamma = 0.90 (focus on immediate rewards)")
    print("  ✓ Epsilon decay = 0.99999 (slow exploration)")
    print("  ✓ Epsilon end = 0.1 (maintain exploration)")
    print("  ✓ Double DQN (prevents Q overestimation)")
    print("  ✓ SmoothL1Loss (stable gradients)")
    print("  ✓ Burnin = 10,000 steps")
    print("  ✓ Update every 3 steps")
    print()
    print(f"Max episodes: {max_episodes}")
    print()

    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Create environment
    env = create_mario_env(world='1-1')

    # Create agent with optimized hyperparameters
    state_shape = (4, 84, 84)
    n_actions = env.action_space.n

    agent = DQNAgent(
        state_shape=state_shape,
        n_actions=n_actions,
        lr=0.00025,              # Research-backed learning rate
        gamma=0.90,              # Lower gamma for Mario
        epsilon_start=1.0,       # Full exploration initially
        epsilon_end=0.1,         # Maintain 10% exploration
        epsilon_decay=0.99999,   # Very slow decay (~40k episodes to reach 0.1)
        buffer_size=100000,      # Large replay buffer
        batch_size=32,           # Standard batch size
        target_update_freq=5000, # Update target network less frequently
        burnin_steps=10000,      # Wait for diverse experiences
        update_every=3           # Update every 3 steps
    )

    # Load checkpoint if provided
    start_episode = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        agent.load(checkpoint_path)
        print(f"✓ Checkpoint loaded! Resuming from epsilon={agent.epsilon:.4f}, steps={agent.steps}")
        print()

    # Training tracking
    episode_rewards = []
    episode_x_positions = []
    episode_lengths = []
    best_x = 0
    total_completions = 0

    # Recent performance window
    recent_window = deque(maxlen=100)

    # Log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'training_{timestamp}.json')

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

            # Store experience
            agent.memory.push(
                np.array(state),
                action,
                reward,
                np.array(next_state),
                done
            )

            # Update agent (handles burnin and update frequency internally)
            loss = agent.update()

            episode_reward += reward
            episode_length += 1
            max_x_pos = max(max_x_pos, info.get('x_pos', 0))
            flag_reached = info.get('flag_get', False)

            state = next_state

            if done:
                break

        # Track progress
        episode_rewards.append(episode_reward)
        episode_x_positions.append(max_x_pos)
        episode_lengths.append(episode_length)
        recent_window.append({
            'x_pos': max_x_pos,
            'flag': flag_reached,
            'reward': episode_reward,
            'length': episode_length
        })

        # Track best progress
        if max_x_pos > best_x:
            best_x = max_x_pos
            print(f"\n🏆 New best X: {best_x}/3200 ({best_x/3200*100:.1f}%), Episode {episode+1}, ε={agent.epsilon:.4f}")
            # Save best model
            agent.save(os.path.join(save_dir, f'dqn_best_x{best_x}.pt'))

        # Track completions
        if flag_reached:
            total_completions += 1
            print(f"\n🎉 LEVEL COMPLETED! Completion #{total_completions}, Episode {episode+1}")
            print(f"   X={max_x_pos}, Reward={episode_reward:.1f}, Steps={episode_length}, ε={agent.epsilon:.4f}")
            # Save completion model
            agent.save(os.path.join(save_dir, f'dqn_completion_{total_completions}_ep{episode+1}.pt'))

        # Periodic reporting and checkpointing
        if (episode + 1) % 100 == 0:
            avg_x = np.mean([e['x_pos'] for e in recent_window])
            avg_reward = np.mean([e['reward'] for e in recent_window])
            avg_length = np.mean([e['length'] for e in recent_window])
            completion_rate = np.mean([e['flag'] for e in recent_window]) * 100

            print(f"\n{'='*80}")
            print(f"Episode {episode+1}/{max_episodes}")
            print(f"{'='*80}")
            print(f"  Recent Performance (last 100 episodes):")
            print(f"    Avg X Position:     {avg_x:.0f}/3200 ({avg_x/3200*100:.1f}%)")
            print(f"    Avg Reward:         {avg_reward:.1f}")
            print(f"    Avg Episode Length: {avg_length:.0f}")
            print(f"    Completion Rate:    {completion_rate:.1f}%")
            print(f"  Overall:")
            print(f"    Best X Position:    {best_x}/3200 ({best_x/3200*100:.1f}%)")
            print(f"    Total Completions:  {total_completions}")
            print(f"  Agent State:")
            print(f"    Epsilon:            {agent.epsilon:.6f}")
            print(f"    Training Steps:     {agent.steps}")
            print(f"    Memory Size:        {len(agent.memory)}")
            print(f"{'='*80}\n")

            # Save periodic checkpoint
            agent.save(os.path.join(save_dir, f'dqn_checkpoint_ep{episode+1}.pt'))

            # Save training log
            log_data = {
                'episode': int(episode + 1),
                'recent_avg_x': float(avg_x),
                'recent_avg_reward': float(avg_reward),
                'recent_completion_rate': float(completion_rate),
                'best_x': int(best_x),
                'total_completions': int(total_completions),
                'epsilon': float(agent.epsilon),
                'steps': int(agent.steps),
                'episode_rewards': [float(r) for r in episode_rewards[-100:]],
                'episode_x_positions': [int(x) for x in episode_x_positions[-100:]]
            }

            with open(log_file, 'a') as f:
                f.write(json.dumps(log_data) + '\n')

        # Early stopping if consistently completing
        if len(recent_window) >= 100:
            recent_completion_rate = np.mean([e['flag'] for e in recent_window])
            if recent_completion_rate >= 0.8:  # 80% completion rate
                print(f"\n{'='*80}")
                print(f"🏆 TRAINING SUCCESS! Agent achieves 80%+ completion rate!")
                print(f"{'='*80}")
                print(f"Total episodes: {episode+1}")
                print(f"Total completions: {total_completions}")
                print(f"Recent completion rate: {recent_completion_rate*100:.1f}%")
                print(f"{'='*80}\n")
                agent.save(os.path.join(save_dir, 'dqn_final_success.pt'))
                break

    # Final save
    agent.save(os.path.join(save_dir, 'dqn_final.pt'))

    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Total episodes:       {episode+1}")
    print(f"Total completions:    {total_completions}")
    print(f"Best X position:      {best_x}/3200 ({best_x/3200*100:.1f}%)")
    print(f"Final epsilon:        {agent.epsilon:.6f}")
    print(f"Training steps:       {agent.steps}")
    print(f"\nCheckpoints saved to: {save_dir}/")
    print(f"Logs saved to:        {log_file}")
    print(f"{'='*80}\n")

    env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Mario with optimized hyperparameters')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--episodes', type=int, default=10000, help='Maximum training episodes')
    parser.add_argument('--save-dir', type=str, default='checkpoints_fixed', help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='logs_fixed', help='Directory to save logs')

    args = parser.parse_args()

    train_mario(
        checkpoint_path=args.checkpoint,
        max_episodes=args.episodes,
        save_dir=args.save_dir,
        log_dir=args.log_dir
    )
