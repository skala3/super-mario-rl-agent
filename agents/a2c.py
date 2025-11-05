"""
Advantage Actor-Critic (A2C) Agent
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class A2CAgent:
    """A2C Agent"""
    def __init__(
        self,
        state_shape,
        n_actions,
        lr=0.0007,
        gamma=0.99,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        n_steps=5,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.state_shape = state_shape
        self.n_actions = n_actions
        self.gamma = gamma
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_steps = n_steps
        self.device = device

        # Import here to avoid circular imports
        from models.networks import ActorCriticNetwork

        # Network
        self.network = ActorCriticNetwork(state_shape, n_actions).to(device)
        self.optimizer = optim.RMSprop(self.network.parameters(), lr=lr, alpha=0.99, eps=1e-5)

        # Storage for n-step returns
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def select_action(self, state, training=True):
        """Select action from policy"""
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            logits, value = self.network(state)
            probs = torch.softmax(logits, dim=-1)

            if training:
                action_dist = torch.distributions.Categorical(probs)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)
                return action.item(), value.item(), log_prob.item()
            else:
                return probs.argmax().item(), None, None

    def store_transition(self, state, action, reward, value, log_prob, done):
        """Store transition in buffer"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def compute_returns(self, next_value):
        """Compute n-step returns"""
        returns = []
        R = next_value

        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            R = reward + self.gamma * R * (1 - done)
            returns.insert(0, R)

        return returns

    def update(self, next_state, done):
        """Update policy using A2C"""
        if len(self.states) < self.n_steps and not done:
            return None

        # Compute next value
        with torch.no_grad():
            if done:
                next_value = 0
            else:
                next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
                _, next_value = self.network(next_state_tensor)
                next_value = next_value.item()

        # Compute returns
        returns = self.compute_returns(next_value)

        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        old_values = torch.FloatTensor(self.values).to(self.device)

        # Get current policy outputs
        action_log_probs, values, entropy = self.network.evaluate_actions(states, actions)

        # Compute advantages
        advantages = returns - values.detach()

        # Policy loss
        policy_loss = -(action_log_probs * advantages).mean()

        # Value loss
        value_loss = nn.MSELoss()(values, returns)

        # Total loss
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Clear buffer
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()

        return loss.item()

    def save(self, filepath):
        """Save model"""
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, filepath)

    def load(self, filepath):
        """Load model"""
        checkpoint = torch.load(filepath)
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
