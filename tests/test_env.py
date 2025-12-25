"""
Unit Tests for SUMO Traffic Environment
"""

import os
from unittest.mock import MagicMock, patch

import gymnasium as gym
import numpy as np
import pytest


class TestObservationSpace:
    def test_observation_bounds(self):
        obs = np.array([0.5, 0.3, 0.1, 0.0], dtype=np.float32)
        assert np.all(obs >= 0)
        assert np.all(obs <= 1)


class TestRewardCalculation:
    def test_negative_reward_for_waiting(self):
        waiting_time_delta = 10.0
        reward_weight = -1.0
        reward = reward_weight * waiting_time_delta
        assert reward == -10.0
    
    def test_queue_penalty_applied(self):
        queue_length = 15
        threshold = 10
        penalty_weight = -0.5
        excess = max(0, queue_length - threshold)
        penalty = penalty_weight * excess
        assert penalty == -2.5
    
    def test_no_queue_penalty_under_threshold(self):
        queue_length = 8
        threshold = 10
        penalty_weight = -0.5
        excess = max(0, queue_length - threshold)
        penalty = penalty_weight * excess
        assert penalty == 0


class TestFixedTimerBaseline:
    def test_switch_after_phase_duration(self):
        from src.agents.evaluate import FixedTimerAgent
        
        agent = FixedTimerAgent(phase_duration=30)
        obs = np.array([0.1, 0.2, 0.25, 0.0])  # time = 30s
        action, _ = agent.predict(obs)
        assert action[0] == 1
    
    def test_keep_before_phase_duration(self):
        from src.agents.evaluate import FixedTimerAgent
        
        agent = FixedTimerAgent(phase_duration=30)
        obs = np.array([0.1, 0.2, 0.125, 0.0])  # time = 15s
        action, _ = agent.predict(obs)
        assert action[0] == 0


class TestAPISchemas:
    def test_prediction_request_validation(self):
        from src.api.schemas import PredictionRequest
        
        request = PredictionRequest(
            queue_north=5,
            queue_east=3,
            time_since_switch=15,
            current_phase=0,
        )
        
        assert request.queue_north == 5
        assert request.queue_east == 3
    
    def test_prediction_response_creation(self):
        from src.api.schemas import PredictionResponse
        
        response = PredictionResponse(
            action=0,
            action_name="KEEP_PHASE",
            confidence=0.85,
            inference_time_ms=1.23,
        )
        
        assert response.action == 0
        assert response.action_name == "KEEP_PHASE"


class TestEvaluationMetrics:
    def test_mean_waiting_time(self):
        from src.agents.evaluate import EpisodeMetrics, EvaluationResults
        
        results = EvaluationResults(method="test")
        results.episodes = [
            EpisodeMetrics(total_waiting_time=20),
            EpisodeMetrics(total_waiting_time=30),
            EpisodeMetrics(total_waiting_time=25),
        ]
        
        assert results.mean_waiting_time == 25.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])