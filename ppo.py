import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

# ==========================================
# 1. ENVIRONMENT SETUP
# ==========================================
# Placeholder: CartPole-v1 allows you to run and render this immediately.
# URP TODO: Replace "CartPole-v1" with your MultiGrid env ID (e.g., "MultiGrid-17x11-v0")
# once your lambda-vector logic is built into the step() function.
ENV_ID = "CartPole-v1" 

# ==========================================
# 2. HYPERPARAMETER TUNING
# ==========================================
# These parameters are passed directly into the PPO model. 
# Adjust these based on the gridworld vs continuous control differences.
PPO_PARAMS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,           # Steps run per environment before a network update
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,             # Discount factor for future rewards
    "clip_range": 0.2,         # Trust region clipping (usually 0.1 to 0.3)
    "ent_coef": 0.0,           # Entropy for exploration (increase to ~0.01 for gridworlds)
    "verbose": 1,
    "tensorboard_log": "./ppo_tensorboard/"
}

# ==========================================
# 3. MAIN FUNCTION
# ==========================================
def main(training_steps=5000, model_save_path="ppo_model"):
    print(f"--- Starting PPO Training for {training_steps} steps ---")
    
    # Create the fast training environment (no rendering)
    env = gym.make(ENV_ID)
    
    # Initialize the PPO Model with the tuned parameters via unpacking (**PPO_PARAMS)
    model = PPO("MlpPolicy", env, **PPO_PARAMS)
    
    # Train the model
    model.learn(total_timesteps=training_steps)
    
    # Save the model
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}.zip")
    env.close()

    # ==========================================
    # 4. RENDERING & TESTING
    # ==========================================
    print("--- Running Evaluation with Rendering ---")
    
    # Recreate the environment with rendering turned on to watch the agent
    eval_env = gym.make(ENV_ID, render_mode="human")
    
    # Load the trained model weights
    loaded_model = PPO.load(model_save_path, env=eval_env)
    
    # Evaluate mathematically (calculates average reward over 5 episodes)
    mean_reward, std_reward = evaluate_policy(loaded_model, eval_env, n_eval_episodes=5)
    print(f"Evaluation over 5 episodes: Mean Reward = {mean_reward:.2f} +/- {std_reward:.2f}")
    
    # Visual Test Loop
    obs, info = eval_env.reset()
    for _ in range(500):
        # PPO predict returns the action and next hidden states (for Recurrent policies)
        action, _states = loaded_model.predict(obs, deterministic=True)
        
        obs, reward, terminated, truncated, info = eval_env.step(action)
        
        if terminated or truncated:
            obs, info = eval_env.reset()
            
    eval_env.close()
    print("--- Test Complete ---")

if __name__ == "__main__":
    # Run a short training loop (5,000 steps) just to prove the PPO architecture works.
    # URP TODO: Increase this to 500,000+ when training your multi-grid robot.
    main(training_steps=1000, model_save_path="ppo_multigrid_test")