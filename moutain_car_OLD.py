import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt

class PolicyNetwork(nn.Module):
    def __init__(self, n_states, n_actions, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_states, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
            nn.Softmax(dim=-1) 
        )
        
    def forward(self, x):
        return self.net(x)

class REINFORCE_Agent():
    def __init__(self, env):
        self.env = env
        # 1. Lowered Learning Rate to prevent weight explosion
        self.learning_rate = 0.001 
        self.gamma = 0.999
        
        n_states = env.observation_space.shape[0]
        n_actions = env.action_space.n
        
        self.policy_net = PolicyNetwork(n_states, n_actions)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)

    def train(self, episodes=500):
        reward_history = []
        moving_avg_history = []
        
        # 2. Setup Batching Variables
        batch_size = 5
        batch_loss = []
        
        for episode in range(episodes):
            state, _ = self.env.reset()
            log_probs = []
            rewards = []
            terminated, truncated = False, False
            
            while not (terminated or truncated):
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action_probs = self.policy_net(state_tensor)
                
                m = Categorical(action_probs)
                action = m.sample()
                
                log_probs.append(m.log_prob(action))
                
                new_state, reward, terminated, truncated, _ = self.env.step(action.item())
                
                # 3. Toned-down Energy Reward Shaping
                position, velocity = new_state
                modified_reward = reward + abs(velocity) * 20
                # modified_reward = reward + 10 * (position + 0.5)**2 + 10 * (velocity)**2
                
                rewards.append(modified_reward)
                state = new_state
                
            returns = []
            G = 0
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.insert(0, G)
            returns = torch.tensor(returns)
            
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)
            
            policy_loss = []
            for log_prob, G in zip(log_probs, returns):
                policy_loss.append(-log_prob * G)
                
            # 4. Store the episode's loss instead of updating immediately
            batch_loss.append(torch.cat(policy_loss).sum())
            
            # 5. Only update network weights every 'batch_size' episodes
            if (episode + 1) % batch_size == 0:
                self.optimizer.zero_grad()
                # Average the loss across the batch
                total_loss = torch.stack(batch_loss).mean()
                total_loss.backward()
                self.optimizer.step()
                # Reset batch
                batch_loss = []
            
            true_reward = -len(rewards) 
            reward_history.append(true_reward)
            moving_avg = np.mean(reward_history[-100:])
            moving_avg_history.append(moving_avg)
            
            if episode % 100 == 0:
                print(f"Episode {episode}, True Reward: {true_reward}, Moving Avg: {moving_avg:.2f}")

        torch.save(self.policy_net.state_dict(), "mountain_car_reinforce.pt")
        print("Model saved to mountain_car_reinforce.pt")

        return reward_history, moving_avg_history

    def test(self, model_path, episodes=3):
        test_env = gym.make('MountainCar-v0', render_mode='human')        
        self.policy_net.load_state_dict(torch.load(model_path))
        self.policy_net.eval() # Set network to evaluation mode
        
        for episode in range(episodes):
            state, _ = test_env.reset()
            terminated, truncated = False, False
            total_reward = 0
            
            while not (terminated or truncated):
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                
                with torch.no_grad():
                    action_probs = self.policy_net(state_tensor)
                    # In test mode, we don't sample randomly. We take the highest probability action.
                    action = torch.argmax(action_probs).item() 
                
                # 'state' contains [position, velocity]
                print(f"Pos: {state[0]:.3f} | Vel: {state[1]:.3f} | Probs (L/N/R): [{action_probs[0][0]:.2f}, {action_probs[0][1]:.2f}, {action_probs[0][2]:.2f}] -> Picked: {action}")
                
                state, reward, terminated, truncated, _ = test_env.step(action)
                total_reward += reward
                
            print(f"Test Episode {episode + 1} Total True Reward: {total_reward}")
            
        test_env.close()

if __name__ == '__main__':
    env = gym.make('MountainCar-v0')
    agent = REINFORCE_Agent(env)
    
    print("Training...")
    raw_rewards, moving_averages = agent.train(episodes=500)
    
    plt.figure(figsize=(8, 4))
    plt.plot(moving_averages, color='red', linewidth=2, label='100-ep Moving Avg')
    plt.title('REINFORCE Moving Average')
    plt.xlabel('Episode')
    plt.ylabel('True Average Reward')
    plt.legend()
    plt.savefig('mountain_car_results.png')
    plt.show()
    
    print("\nTesting the trained policy...")
    agent.test("mountain_car_reinforce.pt")
    
    
    # # Plotting
    # plt.figure(figsize=(12, 5))
    
    # # Plot 1: Raw Rewards
    # plt.subplot(1, 2, 1)
    # plt.plot(raw_rewards, alpha=0.5, label='Raw Reward')
    # plt.plot(moving_averages, color='red', linewidth=2, label='100-ep Moving Avg')
    # plt.title('REINFORCE Training Rewards')
    # plt.xlabel('Episode')
    # plt.ylabel('Total Reward (Max 0)')
    # plt.legend()
    
    # # Plot 2: Zoomed in Moving Average
    # plt.subplot(1, 2, 2)
    # plt.plot(moving_averages, color='red', linewidth=2)
    # plt.title('Moving Average Only')
    # plt.xlabel('Episode')
    # plt.ylabel('Average Reward')
    
    # plt.tight_layout()
    # plt.savefig('mountain_car_reinforce_results.png')
    # plt.show()
    
    # Run the test phase to watch the car