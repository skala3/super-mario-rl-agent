# Super Mario Bros: Deep RL Algorithm Comparison

Train and compare three state-of-the-art deep reinforcement learning algorithms on Super Mario Bros World 1-1:
- **DQN** (Deep Q-Network) - Value-based learning with experience replay
- **PPO** (Proximal Policy Optimization) - Policy gradient with clipping
- **A2C** (Advantage Actor-Critic) - Actor-critic with n-step returns

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Test Environment

```bash
python test_env.py
```

### 3. Train All Algorithms

**Quick test (500 episodes each, ~6-10 hours):**
```bash
python quick_train_all.py
```

**Full training (2000 episodes each, ~24-40 hours):**
```bash
python train_all.py
```

### 4. Monitor Progress

```bash
python check_progress.py
```

### 5. Generate Visualizations

```bash
# Standard visualizations
python visualize_results.py

# Enhanced analysis with detailed metrics
python visualize_enhanced.py
```

### 6. Evaluate Trained Models

```bash
python evaluate_agent.py --algorithm dqn --checkpoint checkpoints/dqn_episode_500.pt --episodes 10
```

## Training Individual Algorithms

```bash
python train.py --algorithm dqn --episodes 2000
python train.py --algorithm ppo --episodes 2000
python train.py --algorithm a2c --episodes 2000
```

## Generated Outputs

### Training Logs
- Location: `logs/{algorithm}_{timestamp}/training_log.json`
- Contains: Episode rewards, X positions, success rates, episode lengths
- Saved every 100 episodes

### Model Checkpoints
- Location: `checkpoints/{algorithm}_episode_{n}.pt`
- Saved every 100 episodes
- Can be loaded for evaluation or further training

### Visualizations
- `comprehensive_comparison.png` - 7-panel detailed comparison
- `metrics_table.png` - Performance metrics table
- `stability_analysis.png` - Variance and stability analysis
- `detailed_analysis_report.txt` - Comprehensive text report
- `learning_curves_comparison.png` - Standard learning curves
- `final_performance_comparison.png` - Bar chart comparisons
- `training_efficiency.png` - Sample efficiency analysis

## Project Structure

```
mario_rl/
├── agents/                      # RL algorithm implementations
│   ├── dqn.py                  # Deep Q-Network
│   ├── ppo.py                  # Proximal Policy Optimization
│   └── a2c.py                  # Advantage Actor-Critic
├── models/                      # Neural network architectures
│   └── networks.py             # CNN for all algorithms
├── logs/                        # Training logs (JSON)
├── checkpoints/                 # Saved model weights
├── visualizations/              # Generated plots and reports
├── train.py                    # Individual algorithm training
├── train_all.py                # Train all (2000 episodes)
├── quick_train_all.py          # Train all (500 episodes)
├── visualize_results.py        # Standard visualizations
├── visualize_enhanced.py       # Enhanced visualizations
├── evaluate_agent.py           # Test trained models
├── check_progress.py           # Monitor training progress
├── test_env.py                 # Environment verification
├── env_wrapper.py              # Environment preprocessing
├── TRAINING_GUIDE.md           # Comprehensive training guide
├── PROJECT_OVERVIEW.md         # Detailed project overview
└── requirements.txt            # Python dependencies
```

## Key Features

- **Complete implementations** of DQN, PPO, and A2C
- **Comprehensive preprocessing**: Frame stacking, grayscale, reward shaping
- **Extensive visualizations**: Learning curves, efficiency, stability analysis
- **Automatic checkpointing** every 100 episodes
- **Progress monitoring** during training
- **Model evaluation** scripts
- **Detailed documentation**

## Algorithm Comparison

| Aspect | DQN | PPO | A2C |
|--------|-----|-----|-----|
| Type | Value-based | Policy gradient | Actor-Critic |
| Sample Efficiency | High | Medium | Low |
| Stability | Very high | High | Medium |
| Complexity | Moderate | High | Low |
| Best For | Discrete actions, stability | Production, balanced | Prototyping, simplicity |

## DQN Implementation Details

### Key Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Gamma (discount) | 0.90 | Prioritizes immediate forward progress over distant rewards |
| Learning Rate | 0.00025 | Standard for Atari/Mario tasks |
| Epsilon Decay | 0.99999 | Slow decay maintains exploration for ~40K episodes |
| Epsilon End | 0.1 | Higher floor prevents local optima |
| Loss Function | SmoothL1 | Better gradient stability than MSE |
| Burnin Period | 10,000 steps | Ensures diverse initial experiences |
| Update Frequency | Every 3 steps | Improves training efficiency |
| Target Update | Every 5,000 steps | Network synchronization interval |

### Double DQN

Uses Double DQN to reduce Q-value overestimation:
- Policy network selects actions
- Target network evaluates those actions
- Prevents optimistic bias that can hurt convergence

### Expected Training Timeline

Based on typical performance:
- Episodes 1-100: Initial exploration
- Episodes 100-500: Consistent 40-60% level progress
- Episodes 500-2000: Occasional 70-80% progress
- Episodes 2000-5000: First level completions
- Episodes 5000-10000: Increasing completion rate (target: 80%+)

## Requirements

- Python 3.7+
- PyTorch 1.9+
- gym-super-mario-bros
- See `requirements.txt` for complete list

## Expected Training Time

- **Quick test (500 episodes/algo)**: 6-10 hours on CPU, 2-4 hours on GPU
- **Full training (2000 episodes/algo)**: 24-40 hours on CPU, 8-16 hours on GPU

## Troubleshooting

- Use `check_progress.py` to monitor training
- Use `test_env.py` to verify environment setup
- Check epsilon value if agent plateaus early (should be >0.9 after 100 episodes)
- For GPU support, ensure CUDA-compatible PyTorch is installed
