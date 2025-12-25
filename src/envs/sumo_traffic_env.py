"""
SUMO Traffic Signal Environment

A custom Gymnasium environment for traffic signal control using SUMO simulation.
"""

import os
import sys
from typing import Any, Dict, Optional, Tuple
import uuid

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# SUMO imports
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    raise ImportError(
        "Please set the SUMO_HOME environment variable. "
        "See: https://sumo.dlr.de/docs/Basics/Basic_Computer_Skills.html#sumo_home"
    )

import traci


class SumoTrafficEnv(gym.Env):
    """
    Custom Gymnasium environment for traffic signal control.
    
    Observation Space:
        [queue_north, queue_east, time_since_switch, current_phase]
    
    Action Space:
        0 = Keep current phase
        1 = Switch to next phase
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(
        self,
        net_file: str,
        route_file: str,
        use_gui: bool = False,
        simulation_step: int = 5,
        max_episode_steps: int = 1000,
        yellow_time: int = 3,
        min_green_time: int = 10,
        reward_config: Optional[Dict] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        
        self.net_file = net_file
        self.route_file = route_file
        self.use_gui = use_gui
        self.simulation_step = simulation_step
        self.max_episode_steps = max_episode_steps
        self.yellow_time = yellow_time
        self.min_green_time = min_green_time
        self.render_mode = render_mode
        
        # Unique label for this environment instance
        self._label = f"env_{uuid.uuid4().hex[:8]}"
        
        self.reward_config = reward_config or {
            "waiting_time_weight": -1.0,
            "queue_penalty_threshold": 10,
            "queue_penalty_weight": -0.5,
            "switch_penalty_weight": -0.02,
        }
        
        self._sumo_binary = "sumo-gui" if use_gui else "sumo"
        self._sumo_cmd = [
            self._sumo_binary,
            "-n", self.net_file,
            "-r", self.route_file,
            "--no-step-log",
            "--waiting-time-memory", "1000",
            "--no-warnings",
            "--time-to-teleport", "-1",
        ]
        
        self._conn = None
        self._tls_id = None
        self._current_phase = 0
        self._time_since_switch = 0
        self._step_count = 0
        self._total_waiting_time = 0
        self._running = False
        
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )
        
        self.action_space = spaces.Discrete(2)
        
        self._north_south_lanes = []
        self._east_west_lanes = []
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        
        # Close existing connection if any
        self._close_sumo()
        
        sumo_cmd = self._sumo_cmd.copy()
        if seed is not None:
            sumo_cmd.extend(["--seed", str(seed)])
        
        # Start SUMO with unique label
        traci.start(sumo_cmd, label=self._label)
        self._conn = traci.getConnection(self._label)
        self._running = True
        
        # Get traffic light ID
        tls_ids = self._conn.trafficlight.getIDList()
        if len(tls_ids) == 0:
            raise RuntimeError("No traffic lights found in the network!")
        self._tls_id = tls_ids[0]
        
        # Setup lane IDs
        if not self._north_south_lanes:
            self._setup_lane_ids()
        
        self._current_phase = 0
        self._time_since_switch = 0
        self._step_count = 0
        self._total_waiting_time = 0
        
        self._conn.trafficlight.setPhase(self._tls_id, self._current_phase)
        
        # Run a few simulation steps to initialize traffic
        for _ in range(10):
            self._conn.simulationStep()
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.action_space.contains(action), f"Invalid action: {action}"
        
        did_switch = False
        
        if action == 1 and self._time_since_switch >= self.min_green_time:
            did_switch = True
            self._execute_phase_switch()
        
        waiting_time_before = self._get_total_waiting_time()
        
        for _ in range(self.simulation_step):
            self._conn.simulationStep()
            self._time_since_switch += 1
        
        waiting_time_after = self._get_total_waiting_time()
        
        reward = self._calculate_reward(
            waiting_time_delta=waiting_time_after - waiting_time_before,
            did_switch=did_switch,
        )
        
        self._step_count += 1
        self._total_waiting_time += waiting_time_after
        
        terminated = self._conn.simulation.getMinExpectedNumber() <= 0
        truncated = self._step_count >= self.max_episode_steps
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _execute_phase_switch(self) -> None:
        # Get number of phases
        num_phases = len(self._conn.trafficlight.getAllProgramLogics(self._tls_id)[0].phases)
        
        # Move to next phase (yellow then green)
        self._current_phase = (self._current_phase + 1) % num_phases
        self._conn.trafficlight.setPhase(self._tls_id, self._current_phase)
        
        for _ in range(self.yellow_time):
            self._conn.simulationStep()
        
        self._current_phase = (self._current_phase + 1) % num_phases
        self._conn.trafficlight.setPhase(self._tls_id, self._current_phase)
        self._time_since_switch = 0
    
    def _get_observation(self) -> np.ndarray:
        queue_north = self._get_queue_length(self._north_south_lanes)
        queue_east = self._get_queue_length(self._east_west_lanes)
        
        observation = np.array([
            min(queue_north, 30) / 30.0,
            min(queue_east, 30) / 30.0,
            min(self._time_since_switch, 120) / 120.0,
            self._current_phase / max(3.0, 1.0),
        ], dtype=np.float32)
        
        return observation
    
    def _get_queue_length(self, lanes: list) -> int:
        total = 0
        for lane in lanes:
            try:
                total += self._conn.lane.getLastStepHaltingNumber(lane)
            except:
                pass
        return total
    
    def _get_total_waiting_time(self) -> float:
        try:
            vehicles = self._conn.vehicle.getIDList()
            return sum(self._conn.vehicle.getWaitingTime(v) for v in vehicles)
        except:
            return 0.0
    
    def _calculate_reward(self, waiting_time_delta: float, did_switch: bool) -> float:
        reward = self.reward_config["waiting_time_weight"] * waiting_time_delta
        
        max_queue = max(
            self._get_queue_length(self._north_south_lanes),
            self._get_queue_length(self._east_west_lanes),
        )
        if max_queue > self.reward_config["queue_penalty_threshold"]:
            excess = max_queue - self.reward_config["queue_penalty_threshold"]
            reward += self.reward_config["queue_penalty_weight"] * excess
        
        if did_switch:
            reward += self.reward_config["switch_penalty_weight"]
        
        return reward
    
    def _setup_lane_ids(self) -> None:
        try:
            all_lanes = self._conn.lane.getIDList()
            
            for lane in all_lanes:
                if lane.startswith(":"):
                    continue  # Skip internal lanes
                    
                edge_id = self._conn.lane.getEdgeID(lane)
                
                # Categorize based on edge name
                if "NC" in edge_id or "SC" in edge_id or "CN" in edge_id or "CS" in edge_id:
                    self._north_south_lanes.append(lane)
                elif "EC" in edge_id or "WC" in edge_id or "CE" in edge_id or "CW" in edge_id:
                    self._east_west_lanes.append(lane)
                else:
                    # Fallback: use shape to determine direction
                    shape = self._conn.lane.getShape(lane)
                    if len(shape) >= 2:
                        dx = abs(shape[-1][0] - shape[0][0])
                        dy = abs(shape[-1][1] - shape[0][1])
                        if dy > dx:
                            self._north_south_lanes.append(lane)
                        else:
                            self._east_west_lanes.append(lane)
        except Exception as e:
            print(f"Warning: Error setting up lanes: {e}")
    
    def _get_info(self) -> Dict[str, Any]:
        return {
            "step": self._step_count,
            "total_waiting_time": self._total_waiting_time,
            "current_phase": self._current_phase,
            "time_since_switch": self._time_since_switch,
            "queue_north": self._get_queue_length(self._north_south_lanes),
            "queue_east": self._get_queue_length(self._east_west_lanes),
            "vehicles_in_simulation": len(self._conn.vehicle.getIDList()) if self._running else 0,
        }
    
    def _close_sumo(self):
        if self._running:
            try:
                self._conn.close()
            except:
                pass
            self._running = False
            self._conn = None
    
    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "human":
            pass
        return None
    
    def close(self) -> None:
        self._close_sumo()


gym.register(
    id="SumoTraffic-v0",
    entry_point="src.envs.sumo_traffic_env:SumoTrafficEnv",
)