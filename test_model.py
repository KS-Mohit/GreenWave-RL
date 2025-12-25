from stable_baselines3 import PPO
from src.envs.sumo_traffic_env import SumoTrafficEnv
import os

# Create environment
env = SumoTrafficEnv(
    net_file="data/sumo_configs/intersection.net.xml",
    route_file="data/sumo_configs/trips.rou.xml",
    use_gui=False,
    max_episode_steps=200,
)

# Load trained model
model = PPO.load("models/ppo_traffic_v1")

# Run one episode
obs, info = env.reset()
total_reward = 0
steps = 0

print("Running trained agent...")
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    steps += 1
    
    if terminated or truncated:
        break

env.close()

print(f"\nResults:")
print(f"  Steps: {steps}")
print(f"  Total Reward: {total_reward:.2f}")
print(f"  Avg Waiting Time: {info['total_waiting_time']/steps:.2f}")