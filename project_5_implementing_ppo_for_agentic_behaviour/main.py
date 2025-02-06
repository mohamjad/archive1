import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gym
import matplotlib.pyplot as plt
from collections import deque

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_policy = nn.Linear(hidden_dim, action_dim)
        self.fc_value = nn.Linear(hidden_dim, 1)
        
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        policy_logits = self.fc_policy(x)
        value = self.fc_value(x)
        return policy_logits, value

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2, k_epochs=10):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.memory = []
        
    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        policy_logits, value = self.policy(state_tensor)
        
        probs = torch.softmax(policy_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        action_log_prob = dist.log_prob(action)
        
        return action.item(), action_log_prob.item(), value.item()
    
    def store_transition(self, state, action, action_log_prob, reward, value, done):
        self.memory.append({
            'state': state,
            'action': action,
            'action_log_prob': action_log_prob,
            'reward': reward,
            'value': value,
            'done': done
        })
    
    def compute_returns(self, rewards, values, dones, next_value=0):
        returns = []
        advantage = []
        gae = 0
        
        for step in reversed(range(len(rewards))):
            if dones[step]:
                delta = rewards[step] - values[step]
                gae = delta
            else:
                delta = rewards[step] + self.gamma * values[step + 1] - values[step]
                gae = delta + self.gamma * 0.95 * gae
            
            returns.insert(0, gae + values[step])
            advantage.insert(0, gae)
        
        return returns, advantage
    
    def update(self):
        if len(self.memory) == 0:
            return
        
        states = torch.FloatTensor([m['state'] for m in self.memory])
        actions = torch.LongTensor([m['action'] for m in self.memory])
        old_log_probs = torch.FloatTensor([m['action_log_prob'] for m in self.memory])
        rewards = [m['reward'] for m in self.memory]
        values = [m['value'] for m in self.memory]
        dones = [m['done'] for m in self.memory]
        
        _, next_value = self.policy(states[-1])
        returns, advantages = self.compute_returns(rewards, values + [next_value.item()], dones)
        
        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        for _ in range(self.k_epochs):
            policy_logits, values_pred = self.policy(states)
            probs = torch.softmax(policy_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy
            
            value_loss = nn.MSELoss()(values_pred.squeeze(), returns)
            
            loss = policy_loss + 0.5 * value_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        self.memory = []

def train_ppo(env, agent, episodes=500, max_steps=500, update_frequency=20):
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(episodes):
        state = env.reset()[0]
        total_reward = 0
        steps = 0
        done = False
        
        while not done and steps < max_steps:
            action, action_log_prob, value = agent.select_action(state)
            next_state, reward, done, truncated, info = env.step(action)
            done = done or truncated
            
            agent.store_transition(state, action, action_log_prob, reward, value, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        if len(agent.memory) >= update_frequency:
            agent.update()
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_length = np.mean(episode_lengths[-50:])
            print(f"Episode {episode + 1}/{episodes} - Avg Reward: {avg_reward:.2f}, Avg Length: {avg_length:.2f}")
    
    return episode_rewards, episode_lengths

def plot_training_progress(episode_rewards, episode_lengths):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(episode_rewards)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('PPO Training - Episode Rewards')
    ax1.grid(True)
    
    window = 50
    if len(episode_rewards) > window:
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(episode_rewards)), moving_avg, 'r-', label=f'{window}-episode average')
        ax1.legend()
    
    ax2.plot(episode_lengths)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('PPO Training - Episode Lengths')
    ax2.grid(True)
    
    if len(episode_lengths) > window:
        moving_avg = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, len(episode_lengths)), moving_avg, 'r-', label=f'{window}-episode average')
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig('data/ppo_training.png')
    print("\nTraining progress plots saved to data/ppo_training.png")

def main():
    print("=" * 50)
    print("Implementing PPO for Agentic Behavior")
    print("=" * 50)
    
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    
    agent = PPOAgent(state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2, k_epochs=10)
    
    print("\nStarting PPO training...")
    episode_rewards, episode_lengths = train_ppo(env, agent, episodes=500, update_frequency=20)
    
    plot_training_progress(episode_rewards, episode_lengths)
    
    print("\nTraining complete!")
    env.close()

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
