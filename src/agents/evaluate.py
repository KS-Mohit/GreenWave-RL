"""
Evaluation Script for Traffic Signal RL Agent
"""

import argparse
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy import stats
from stable_baselines3 import PPO
from tqdm import tqdm

from src.envs.sumo_traffic_env import SumoTrafficEnv


@dataclass
class EpisodeMetrics:
    total_reward: float = 0.0
    total_waiting_time: float = 0.0
    max_queue_length: int = 0
    throughput: int = 0
    episode_length: int = 0
    switches: int = 0


@dataclass
class EvaluationResults:
    method: str
    episodes: List[EpisodeMetrics] = field(default_factory=list)
    
    @property
    def mean_reward(self) -> float:
        return np.mean([e.total_reward for e in self.episodes])
    
    @property
    def mean_waiting_time(self) -> float:
        return np.mean([e.total_waiting_time for e in self.episodes])
    
    @property
    def mean_max_queue(self) -> float:
        return np.mean([e.max_queue_length for e in self.episodes])
    
    @property
    def mean_throughput(self) -> float:
        return np.mean([e.throughput for e in self.episodes])
    
    @property
    def std_waiting_time(self) -> float:
        return np.std([e.total_waiting_time for e in self.episodes])
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "n_episodes": len(self.episodes),
            "mean_reward": float(self.mean_reward),
            "mean_waiting_time": float(self.mean_waiting_time),
            "std_waiting_time": float(self.std_waiting_time),
            "mean_max_queue": float(self.mean_max_queue),
            "mean_throughput": float(self.mean_throughput),
        }


class FixedTimerAgent:
    def __init__(self, phase_duration: int = 30):
        self.phase_duration = phase_duration
        self.time_in_phase = 0
    
    def predict(self, observation: np.ndarray, deterministic: bool = True):
        time_since_switch = observation[2] * 120
        
        if time_since_switch >= self.phase_duration:
            self.time_in_phase = 0
            return np.array([1]), None
        else:
            self.time_in_phase += 5
            return np.array([0]), None
    
    def reset(self):
        self.time_in_phase = 0


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_env(config: Dict[str, Any]) -> SumoTrafficEnv:
    env_config = config["environment"]
    
    return SumoTrafficEnv(
        net_file=os.path.join(env_config["sumo_config_dir"], env_config["net_file"]),
        route_file=os.path.join(env_config["sumo_config_dir"], env_config["route_file"]),
        use_gui=False,
        simulation_step=env_config.get("simulation_step", 5),
        max_episode_steps=env_config.get("max_episode_steps", 1000),
    )


def evaluate_agent(env, agent, n_episodes: int, method_name: str = "Agent") -> EvaluationResults:
    results = EvaluationResults(method=method_name)
    
    for episode in tqdm(range(n_episodes), desc=f"Evaluating {method_name}"):
        metrics = EpisodeMetrics()
        
        if hasattr(agent, "reset"):
            agent.reset()
        
        obs, info = env.reset(seed=episode)
        done = False
        
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            
            if isinstance(action, np.ndarray):
                action = action[0] if action.ndim > 0 else int(action)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            metrics.total_reward += reward
            metrics.episode_length += 1
            
            if action == 1:
                metrics.switches += 1
            
            current_max_queue = max(info.get("queue_north", 0), info.get("queue_east", 0))
            metrics.max_queue_length = max(metrics.max_queue_length, current_max_queue)
        
        metrics.total_waiting_time = info.get("total_waiting_time", 0) / max(metrics.episode_length, 1)
        metrics.throughput = 1000 - info.get("vehicles_in_simulation", 0)
        
        results.episodes.append(metrics)
    
    return results


def compare_agents(rl_results: EvaluationResults, baseline_results: EvaluationResults) -> Dict[str, Any]:
    waiting_time_improvement = (
        (baseline_results.mean_waiting_time - rl_results.mean_waiting_time)
        / max(baseline_results.mean_waiting_time, 0.001) * 100
    )
    
    queue_improvement = (
        (baseline_results.mean_max_queue - rl_results.mean_max_queue)
        / max(baseline_results.mean_max_queue, 0.001) * 100
    )
    
    throughput_improvement = (
        (rl_results.mean_throughput - baseline_results.mean_throughput)
        / max(baseline_results.mean_throughput, 0.001) * 100
    )
    
    rl_waiting = [e.total_waiting_time for e in rl_results.episodes]
    baseline_waiting = [e.total_waiting_time for e in baseline_results.episodes]
    
    t_stat, p_value = stats.ttest_ind(rl_waiting, baseline_waiting)
    
    return {
        "waiting_time_improvement_pct": float(waiting_time_improvement),
        "queue_improvement_pct": float(queue_improvement),
        "throughput_improvement_pct": float(throughput_improvement),
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "statistically_significant": p_value < 0.05,
    }


def generate_plots(rl_results: EvaluationResults, baseline_results: EvaluationResults, output_dir: str) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    sns.set_style("whitegrid")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    data = pd.DataFrame({
        "Waiting Time (s)": [e.total_waiting_time for e in rl_results.episodes] + 
                           [e.total_waiting_time for e in baseline_results.episodes],
        "Method": ["RL Agent"] * len(rl_results.episodes) + 
                  ["Fixed Timer"] * len(baseline_results.episodes),
    })
    
    sns.boxplot(x="Method", y="Waiting Time (s)", data=data, ax=axes[0], palette=["#2ecc71", "#e74c3c"])
    axes[0].set_title("Average Waiting Time Distribution", fontsize=14, fontweight="bold")
    
    axes[1].hist([e.total_waiting_time for e in rl_results.episodes], bins=20, alpha=0.7, label="RL Agent", color="#2ecc71")
    axes[1].hist([e.total_waiting_time for e in baseline_results.episodes], bins=20, alpha=0.7, label="Fixed Timer", color="#e74c3c")
    axes[1].set_xlabel("Waiting Time (s)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Waiting Time Histogram", fontsize=14, fontweight="bold")
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path / "waiting_time_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Plots saved to {output_path}/")


def main():
    parser = argparse.ArgumentParser(description="Evaluate traffic signal RL agent")
    parser.add_argument("--model", type=str, default="models/ppo_traffic_v1.zip")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--output", type=str, default="reports")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--compare", action="store_true")
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    env = create_env(config)
    
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    print("\nEvaluating Fixed Timer Baseline")
    
    baseline_config = config.get("evaluation", {}).get("baseline", {})
    baseline = FixedTimerAgent(phase_duration=baseline_config.get("phase_duration", 30))
    baseline_results = evaluate_agent(env, baseline, args.episodes, method_name="Fixed Timer")
    
    print(f"\nBaseline Results:")
    print(f"   Mean Waiting Time: {baseline_results.mean_waiting_time:.2f}s")
    print(f"   Mean Max Queue: {baseline_results.mean_max_queue:.1f}")
    
    if not args.baseline_only:
        print("\nEvaluating RL Agent")
        
        model = PPO.load(args.model)
        rl_results = evaluate_agent(env, model, args.episodes, method_name="RL Agent")
        
        print(f"\nRL Agent Results:")
        print(f"   Mean Waiting Time: {rl_results.mean_waiting_time:.2f}s")
        print(f"   Mean Max Queue: {rl_results.mean_max_queue:.1f}")
        
        comparison = compare_agents(rl_results, baseline_results)
        
        print(f"\nImprovement:")
        print(f"   Waiting Time: {comparison['waiting_time_improvement_pct']:.1f}% reduction")
        print(f"   Max Queue: {comparison['queue_improvement_pct']:.1f}% reduction")
        print(f"   Statistically Significant: {comparison['statistically_significant']}")
        
        if args.compare:
            generate_plots(rl_results, baseline_results, args.output)
        
        results_path = Path(args.output) / "evaluation_results.json"
        with open(results_path, "w") as f:
            json.dump({
                "rl_agent": rl_results.to_dict(),
                "baseline": baseline_results.to_dict(),
                "comparison": comparison,
            }, f, indent=2)
        print(f"\nResults saved to {results_path}")
    
    env.close()
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()