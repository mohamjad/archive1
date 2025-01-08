import numpy as np
import gym
import matplotlib.pyplot as plt
from collections import defaultdict

class QLearningAgent:
    def __init__(self, env, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.env = env
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        self.action_space_size = env.action_space.n
        self.state_space_size = env.observation_space.shape[0]
        
        self.q_table = defaultdict(lambda: np.zeros(self.action_space_size))
        self.discretize_bins = 20
        
    def discretize_state(self, state):
        state_bounds = list(zip(self.env.observation_space.low, self.env.observation_space.high))
        state_bounds[1] = (-2.4, 2.4)
        state_bounds[3] = (-0.2095, 0.2095)
        
        discretized = []
        for i in range(len(state)):
            bound = state_bounds[i]
            discretized.append(int(np.digitize(state[i], np.linspace(bound[0], bound[1], self.discretize_bins - 1))))
        return tuple(discretized)
    
    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            state_discrete = self.discretize_state(state)
            return np.argmax(self.q_table[state_discrete])
    
    def update_q_table(self, state, action, reward, next_state, done):
        state_discrete = self.discretize_state(state)
        next_state_discrete = self.discretize_state(next_state)
        
        current_q = self.q_table[state_discrete][action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state_discrete])
        
        self.q_table[state_discrete][action] = current_q + self.lr * (target_q - current_q)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train(self, episodes=1000):
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(episodes):
            state = self.env.reset()[0]
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                action = self.choose_action(state)
                next_state, reward, done, truncated, info = self.env.step(action)
                done = done or truncated
                
                self.update_q_table(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
                steps += 1
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_length = np.mean(episode_lengths[-100:])
                print(f"Episode {episode + 1}/{episodes} - Avg Reward: {avg_reward:.2f}, Avg Length: {avg_length:.2f}, Epsilon: {self.epsilon:.3f}")
        
        return episode_rewards, episode_lengths
    
    def test(self, episodes=10, render=False):
        total_rewards = []
        
        for episode in range(episodes):
            state = self.env.reset()[0]
            total_reward = 0
            done = False
            
            while not done:
                if render:
                    self.env.render()
                
                action = self.choose_action(state)
                next_state, reward, done, truncated, info = self.env.step(action)
                done = done or truncated
                
                state = next_state
                total_reward += reward
            
            total_rewards.append(total_reward)
            print(f"Test Episode {episode + 1}: Reward = {total_reward}")
        
        print(f"\nAverage test reward: {np.mean(total_rewards):.2f}")
        return total_rewards

def plot_training_progress(episode_rewards, episode_lengths):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(episode_rewards)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Rewards')
    ax1.grid(True)
    
    window = 50
    if len(episode_rewards) > window:
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(episode_rewards)), moving_avg, 'r-', label=f'{window}-episode average')
        ax1.legend()
    
    ax2.plot(episode_lengths)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('Episode Lengths')
    ax2.grid(True)
    
    if len(episode_lengths) > window:
        moving_avg = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, len(episode_lengths)), moving_avg, 'r-', label=f'{window}-episode average')
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig('data/training_progress.png')
    print("\nTraining progress plots saved to data/training_progress.png")

def main():
    print("=" * 50)
    print("Simple RL with OpenAI Gym - Q-Learning")
    print("=" * 50)
    
    env = gym.make('CartPole-v1')
    print(f"Environment: {env.spec.id}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    agent = QLearningAgent(env, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995)
    
    print("\nStarting training...")
    episode_rewards, episode_lengths = agent.train(episodes=1000)
    
    plot_training_progress(episode_rewards, episode_lengths)
    
    print("\nTesting agent...")
    test_rewards = agent.test(episodes=10, render=False)
    
    env.close()
    print("\nTraining complete!")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()
