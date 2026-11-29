import gymnasium as gym
from stable_baselines3 import DQN

# 1. Setup Environment for Training
# We omit render_mode="human" here because rendering slows down training significantly.
env = gym.make("CartPole-v1")

# 2. Initialize the DQN Model
# "MlpPolicy" tells SB3 to use a standard Multi-Layer Perceptron (feedforward neural network).
# verbose=1 prints training metrics to the console.
# model = DQN("MlpPolicy", env, verbose=1, learning_rate=1e-3, buffer_size=50000)

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.0015,          
    buffer_size=50000,           
    learning_starts=3000,        # Crucial for CartPole
    exploration_fraction=0.2,    
    batch_size=64,               
    target_update_interval=1000,   
    tensorboard_log="./dqn_tensorboard/", # Defines where logs are saved
    verbose=1
)

# 3. Train the Agent
print("Starting training...")
# 20,000 timesteps is usually enough for CartPole to learn a decent balancing policy.
model.learn(total_timesteps=30000)
print("Training complete!")

# Save the model after training
model.save("dqn_cartpole_model")





# TEST
# 4. Test the Trained Agent
# We recreate the environment with rendering turned on to watch the agent perform.
eval_env = gym.make("CartPole-v1", render_mode="human")
model = DQN.load("dqn_cartpole_model", env=eval_env)

observation, info = eval_env.reset()

for step in range(500):
    # Instead of env.action_space.sample(), we ask the model to predict the best action.
    # deterministic=True tells the model to pick the absolute best action, without random exploration.
    action, _states = model.predict(observation, deterministic=True)
    
    observation, reward, terminated, truncated, info = eval_env.step(action)
    
    if terminated or truncated:
        observation, info = eval_env.reset()

eval_env.close()
