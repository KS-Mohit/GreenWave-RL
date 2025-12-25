"""
Training Script for Traffic Signal RL Agent
"""

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.envs.sumo_traffic_env import SumoTrafficEnv


class SimpleCallback(BaseCallback):
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
    
    def _on_step(self) -> bool:
        if self.locals.get("dones") is not None:
            for idx, done in enumerate(self.locals["dones"]):
                if done and "episode" in self.locals["infos"][idx]:
                    reward = self.locals["infos"][idx]["episode"]["r"]
                    self.episode_rewards.append(reward)
                    if len(self.episode_rewards) % 5 == 0:
                        print(f"Episode {len(self.episode_rewards)}: Reward = {reward:.2f}, Avg = {np.mean(self.episode_rewards[-10:]):.2f}")
        return True


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train(config: Dict[str, Any], timesteps: int = None) -> PPO:
    training_config = config["training"]
    env_config = config["environment"]
    
    print("\n" + "="*60)
    print("Creating environment...")
    print("="*60)
    
    # Create single environment
    env = SumoTrafficEnv(
        net_file=os.path.join(env_config["sumo_config_dir"], env_config["net_file"]),
        route_file=os.path.join(env_config["sumo_config_dir"], env_config["route_file"]),
        use_gui=env_config.get("use_gui", False),
        simulation_step=env_config.get("simulation_step", 5),
        max_episode_steps=env_config.get("max_episode_steps", 1000),
        yellow_time=env_config.get("yellow_time", 3),
        min_green_time=env_config.get("min_green_time", 10),
    )
    env = Monitor(env)
    
    print("Environment created successfully!")
    
    # Create PPO model
    print("\nCreating PPO model...")
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=training_config.get("learning_rate", 3e-4),
        n_steps=training_config.get("n_steps", 2048),
        batch_size=training_config.get("batch_size", 64),
        n_epochs=training_config.get("n_epochs", 10),
        gamma=training_config.get("gamma", 0.99),
        gae_lambda=training_config.get("gae_lambda", 0.95),
        clip_range=training_config.get("clip_range", 0.2),
        ent_coef=training_config.get("ent_coef", 0.01),
        vf_coef=training_config.get("vf_coef", 0.5),
        max_grad_norm=training_config.get("max_grad_norm", 0.5),
        seed=training_config.get("seed", 42),
        device=training_config.get("device", "auto"),
        verbose=1,
    )
    
    # Callbacks
    callbacks = [
        SimpleCallback(),
        CheckpointCallback(
            save_freq=5000,
            save_path="models/checkpoints",
            name_prefix="ppo_traffic",
        ),
    ]
    
    # Train
    total_timesteps = timesteps or training_config.get("total_timesteps", 500000)
    print(f"\nStarting training for {total_timesteps:,} timesteps...")
    print("="*60 + "\n")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        env.close()
    
    # Save model
    model.save("models/ppo_traffic_v1")
    print("\n" + "="*60)
    print("Model saved to models/ppo_traffic_v1.zip")
    print("="*60)
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train PPO agent")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--wandb-offline", action="store_true")
    
    args = parser.parse_args()
    
    # Create directories
    Path("models").mkdir(exist_ok=True)
    Path("models/checkpoints").mkdir(exist_ok=True)
    
    # Load config and train
    config = load_config(args.config)
    train(config, timesteps=args.timesteps)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()