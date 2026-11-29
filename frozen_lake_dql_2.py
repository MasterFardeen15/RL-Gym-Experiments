import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, in_states, h1_nodes, out_actions):
        super().__init__()
        self.fc1 = nn.Linear(in_states, h1_nodes)
        self.out = nn.Linear(h1_nodes, out_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.out(x)
        return x

class ReplayMemory():
    def __init__(self, maxlen):
        self.memory = deque([], maxlen=maxlen)
    
    def append(self, transition):
        self.memory.append(transition)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)

    def __len__(self):
        return len(self.memory)

class FrozenLakeDQL():
    # Test 5 Hyperparameters
    learning_rate_a = 0.0001
    discount_factor_g = 0.99
    network_sync_rate = 500
    replay_memory_size = 10000
    mini_batch_size = 128
    h1_layer_nodes = 128
    epsilon_decay_rate = (1/25000) # 0.00004

    loss_fn = nn.MSELoss()
    optimizer = None
    ACTIONS = ['L','D','R','U']

    def train(self, episodes, render=False, is_slippery=False):
        env = gym.make('FrozenLake-v1', map_name="8x8", is_slippery=is_slippery, render_mode='human' if render else None)
        num_states = env.observation_space.n
        num_actions = env.action_space.n
        
        epsilon = 1
        memory = ReplayMemory(self.replay_memory_size)

        # Updated to 128 hidden nodes
        policy_dqn = DQN(in_states=num_states, h1_nodes=self.h1_layer_nodes, out_actions=num_actions)
        target_dqn = DQN(in_states=num_states, h1_nodes=self.h1_layer_nodes, out_actions=num_actions)
        target_dqn.load_state_dict(policy_dqn.state_dict())

        print('Policy (random, before training):')
        self.print_dqn(policy_dqn)

        self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)

        rewards_per_episode = np.zeros(episodes)
        epsilon_history = []
        
        # Array to track Max Q-value for State 0
        q_values_state0 = np.zeros(episodes)

        step_count=0
            
        for i in range(episodes):
            state = env.reset()[0]
            terminated = False
            truncated = False

            # Record Max Q-Value for starting state at the beginning of each episode
            with torch.no_grad():
                q_values_state0[i] = policy_dqn(self.state_to_dqn_input(0, num_states)).max().item()

            while(not terminated and not truncated):
                if random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    with torch.no_grad():
                        action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()

                new_state,reward,terminated,truncated,_ = env.step(action)
                memory.append((state, action, new_state, reward, terminated)) 
                state = new_state
                step_count+=1

            if reward == 1:
                rewards_per_episode[i] = 1

            if len(memory)>self.mini_batch_size and np.sum(rewards_per_episode)>0:
                mini_batch = memory.sample(self.mini_batch_size)
                self.optimize(mini_batch, policy_dqn, target_dqn)        

                # Faster Epsilon Decay: hits 0 at 15,000 episodes
                # epsilon = max(epsilon - (2/episodes), 0)
                epsilon = max(epsilon - self.epsilon_decay_rate, 0.05)
                epsilon_history.append(epsilon)

                if step_count > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    step_count=0

        env.close()
        torch.save(policy_dqn.state_dict(), "frozen_lake_dql.pt")

        # Create 3-plot layout
        plt.figure(figsize=(15, 5))

        # Plot 1: Moving Average Reward
        moving_avg_rewards = np.zeros(episodes)
        for x in range(episodes):
            moving_avg_rewards[x] = np.mean(rewards_per_episode[max(0, x-100):(x+1)])
        plt.subplot(131)
        plt.title('Moving Avg Reward (Last 100 eps)')
        plt.plot(moving_avg_rewards)
        
        # Plot 2: Max Q-Value for State 0
        plt.subplot(132)
        plt.title('Max Q-Value for State 0')
        plt.plot(q_values_state0)
        
        # Plot 3: Epsilon Decay
        plt.subplot(133)
        plt.title('Epsilon Decay')
        plt.plot(epsilon_history)
        
        plt.tight_layout()
        plt.savefig(f'frozen_lake_dql.png')

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        num_states = policy_dqn.fc1.in_features
        current_q_list = []
        target_q_list = []

        for state, action, new_state, reward, terminated in mini_batch:
            if terminated: 
                target = torch.FloatTensor([reward])
            else:
                with torch.no_grad():
                    target = torch.FloatTensor(
                        reward + self.discount_factor_g * target_dqn(self.state_to_dqn_input(new_state, num_states)).max()
                    )

            current_q = policy_dqn(self.state_to_dqn_input(state, num_states))
            current_q_list.append(current_q)
            target_q = target_dqn(self.state_to_dqn_input(state, num_states)) 
            target_q[action] = target
            target_q_list.append(target_q)
                
        loss = self.loss_fn(torch.stack(current_q_list), torch.stack(target_q_list))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def state_to_dqn_input(self, state:int, num_states:int)->torch.Tensor:
        input_tensor = torch.zeros(num_states)
        input_tensor[state] = 1
        return input_tensor

    def test(self, episodes, is_slippery=False):
        env = gym.make('FrozenLake-v1', map_name="8x8", is_slippery=is_slippery, render_mode='human')
        num_states = env.observation_space.n
        num_actions = env.action_space.n

        policy_dqn = DQN(in_states=num_states, h1_nodes=self.h1_layer_nodes, out_actions=num_actions) 
        policy_dqn.load_state_dict(torch.load("frozen_lake_dql.pt"))
        policy_dqn.eval()    

        print('Policy (trained):')
        self.print_dqn(policy_dqn)

        for i in range(episodes):
            state = env.reset()[0]
            terminated = False
            truncated = False            
            while(not terminated and not truncated):  
                with torch.no_grad():
                    action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()
                state,reward,terminated,truncated,_ = env.step(action)
        env.close()

    def print_dqn(self, dqn):
        num_states = dqn.fc1.in_features
        for s in range(num_states):
            q_values = ''
            for q in dqn(self.state_to_dqn_input(s, num_states)).tolist():
                q_values += "{:+.2f}".format(q)+' ' 
            q_values=q_values.rstrip()              
            best_action = self.ACTIONS[dqn(self.state_to_dqn_input(s, num_states)).argmax()]
            print(f'{s:02},{best_action},[{q_values}]', end=' ')         
            if (s+1)%8==0:
                print() 

if __name__ == '__main__':
    frozen_lake = FrozenLakeDQL()
    is_slippery = True

    # Run Test A (Deterministic)
    # frozen_lake.train(30000, is_slippery=False)
    
    # Run Test B (Stochastic - run this AFTER Test A finishes, by commenting Test A and uncommenting this)
    # frozen_lake.train(30000, is_slippery=True)
# 
    frozen_lake.test(5, is_slippery=is_slippery)
    