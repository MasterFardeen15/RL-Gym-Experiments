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
        self.learning_rate = 0.002
        self.gamma = 0.99 # 0.99 focuses the agent on the next ~100 steps of momentum
        
        n_states = env.observation_space.shape[0]
        n_actions = env.action_space.n
        
        self.policy_net = PolicyNetwork(n_states, n_actions)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)

    def normalize_state(self, state):
        """
        Scales both position [-1.2, 0.6] and velocity [-0.07, 0.07] 
        to [-1.0, 1.0] so the neural network can see velocity changes clearly.
        """
        pos, vel = state
        norm_pos = (pos + 0.3) / 0.9
        norm_vel = vel / 0.07
        return np.array([norm_pos, norm_vel], dtype=np.float32)

    def calc_energy(self, state):
        """
        Calculates mechanical energy using height from valley floor (-0.5) 
        and normalized velocity.
        """
        pos, vel = state
        potential_energy = (pos + 0.5) ** 2
        kinetic_energy = (vel / 0.07) ** 2
        return potential_energy + kinetic_energy

    def train(self, episodes=500):
        reward_history = []
        moving_avg_history = []
        
        for episode in range(episodes):
            state, _ = self.env.reset()
            log_probs = []
            rewards = []
            terminated, truncated = False, False
            
            while not (terminated or truncated):
                # 1. Normalize state before passing to the network
                norm_state = self.normalize_state(state)
                state_tensor = torch.FloatTensor(norm_state).unsqueeze(0)
                
                action_probs = self.policy_net(state_tensor)
                m = Categorical(action_probs)
                action = m.sample()
                log_probs.append(m.log_prob(action))
                
                new_state, reward, terminated, truncated, _ = self.env.step(action.item())
                
                # 2. Potential-Based Energy Difference Reward Shaping (Delta E)
                old_energy = self.calc_energy(state)
                new_energy = self.calc_energy(new_state)
                
                # Positive if action increased car's energy, negative if it lost energy
                energy_diff = (new_energy - old_energy) * 50.0
                
                # Add a small step penalty (-0.1) and a large goal bonus (+50) when flag is reached
                modified_reward = energy_diff - 0.1
                if terminated:
                    modified_reward += 50.0
                
                rewards.append(modified_reward)
                state = new_state
                
            # Calculate discounted returns (G_t)
            returns = []
            G = 0
            for r in reversed(rewards):
                G = r + self.gamma * G
                returns.insert(0, G)
            returns = torch.tensor(returns, dtype=torch.float32)
            
            # Normalize returns
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)
            
            # Calculate Policy Gradient Loss
            policy_loss = []
            for log_prob, G in zip(log_probs, returns):
                policy_loss.append(-log_prob * G)
                
            self.optimizer.zero_grad()
            total_loss = torch.cat(policy_loss).sum()
            total_loss.backward()
            
            # 3. Gradient Clipping prevents sudden weight explosions / policy collapse
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Track true raw environment score (-200 to -85)
            true_reward = -len(rewards) 
            reward_history.append(true_reward)
            moving_avg = np.mean(reward_history[-100:])
            moving_avg_history.append(moving_avg)
            
            if episode % 50 == 0:
                print(f"Episode {episode:3d} | True Score: {true_reward:4d} | 100-ep Avg: {moving_avg:.1f}")

        torch.save(self.policy_net.state_dict(), "mountain_car_reinforce.pt")
        print("Model saved to mountain_car_reinforce.pt")

        return reward_history, moving_avg_history

    def test(self, model_path, episodes=3):
        test_env = gym.make('MountainCar-v0', render_mode='human')        
        self.policy_net.load_state_dict(torch.load(model_path))
        self.policy_net.eval()
        
        for episode in range(episodes):
            state, _ = test_env.reset()
            terminated, truncated = False, False
            total_reward = 0
            step = 0
            
            while not (terminated or truncated):
                # CRITICAL: Must normalize state in test() just like in train()!
                norm_state = self.normalize_state(state)
                state_tensor = torch.FloatTensor(norm_state).unsqueeze(0)
                
                with torch.no_grad():
                    action_probs = self.policy_net(state_tensor)
                    action = torch.argmax(action_probs).item() 
                
                # Print every 10th step so the console is easy to read
                if step % 10 == 0:
                    print(f"Step {step:3d} | Pos: {state[0]:+.3f} | Vel: {state[1]:+.4f} | "
                          f"Probs (L/N/R): [{action_probs[0][0]:.2f}, {action_probs[0][1]:.2f}, {action_probs[0][2]:.2f}] -> Action: {action}")
                
                state, reward, terminated, truncated, _ = test_env.step(action)
                total_reward += reward
                step += 1
                
            print(f"--- Test Episode {episode + 1} Finished! Total True Score: {total_reward} ---\n")
            
        test_env.close()

if __name__ == '__main__':
    env = gym.make('MountainCar-v0')
    agent = REINFORCE_Agent(env)
    
    print("Training REINFORCE with Normalized States & Delta-Energy Shaping...")
    raw_rewards, moving_averages = agent.train(episodes=500)
    
    plt.figure(figsize=(10, 4))
    plt.plot(raw_rewards, alpha=0.4, label='Raw Episode Score')
    plt.plot(moving_averages, color='red', linewidth=2, label='100-ep Moving Avg')
    plt.title('REINFORCE on MountainCar-v0')
    plt.xlabel('Episode')
    plt.ylabel('True Score (Higher is Better)')
    plt.legend()
    plt.savefig('mountain_car_results.png')
    plt.show()
    
    print("\nTesting the trained policy...")
    agent.test("mountain_car_reinforce.pt")