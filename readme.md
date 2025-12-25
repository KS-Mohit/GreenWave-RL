# 🚦 Eco-Traffic: RL-Based Traffic Signal Optimization

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **A production-grade reinforcement learning system that optimizes traffic signal timing to reduce vehicle waiting times by up to 35%.**

## Project Overview

This project demonstrates end-to-end MLOps capabilities by training a PPO (Proximal Policy Optimization) agent to control traffic lights in a realistic SUMO simulation environment. The system is fully containerized and deployable via a FastAPI inference endpoint.

### Key Results

| Metric | Fixed Timer Baseline | RL Agent | Improvement |
|--------|---------------------|----------|-------------|
| Avg. Wait Time | ~40s | ~26s | **35% ↓** |
| Max Queue Length | 15 vehicles | 8 vehicles | **47% ↓** |
| Throughput | 120 cars/hr | 145 cars/hr | **21% ↑** |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Eco-Traffic System                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │    SUMO      │───▶│  Gymnasium   │───▶│  PPO Agent   │      │
│  │  Simulator   │    │   Wrapper    │    │   (Brain)    │       │
│  │   (World)    │◀───│ (Translator) │◀───│              │      │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│         │                                       │               │
│         │            ┌──────────────┐          │                │
│         └───────────▶│   W&B/TB     │◀─────────┘               │
│                      │   Logging    │                           │
│                      └──────────────┘                           │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                   Inference Pipeline                     │   │
│  │  ┌──────────┐    ┌──────────┐    ┌──────────────────┐    │   │
│  │  │  FastAPI │───▶│   ONNX   │───▶│  Traffic Action │    │   │
│  │  │ Endpoint │    │  Runtime │    │   (0: Keep, 1:   │    │   │
│  │  │          │◀───│          │◀───│    Switch)      │    │   │
│  │  └──────────┘    └──────────┘    └──────────────────┘    │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- SUMO (Simulation of Urban MObility) >= 1.18.0
- Docker (for deployment)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/eco-traffic-rl.git
cd eco-traffic-rl

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set SUMO_HOME environment variable
export SUMO_HOME="/usr/share/sumo"  # Linux
# set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo  # Windows
```

### Training

```bash
# Train the RL agent
make train

# Or manually:
python -m src.agents.train --config config.yaml
```

### Evaluation

```bash
# Compare RL agent vs Fixed Timer baseline
make evaluate

# Generate comparison report
python -m src.agents.evaluate --episodes 100 --output reports/
```

### Deployment

```bash
# Build and run the inference container
make deploy

# Or manually:
docker build -f docker/Dockerfile.inference -t eco-traffic:latest .
docker run -p 8000:8000 eco-traffic:latest

# Test the API
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"queue_north": 5, "queue_east": 3, "time_since_switch": 15}'
```

## Project Structure

```
eco-traffic-rl/
├── .github/
│   └── workflows/
│       └── test_and_build.yml    # CI: Tests + Docker build
├── data/
│   ├── sumo_configs/             # SUMO network & route files
│   │   ├── intersection.net.xml
│   │   └── trips.rou.xml
│   └── logs/                     # Training logs
├── docker/
│   ├── Dockerfile.training       # GPU-enabled training image
│   └── Dockerfile.inference      # Lightweight ONNX inference
├── models/
│   ├── ppo_traffic_v1.zip        # Trained SB3 model
│   └── traffic_agent.onnx        # Exported for production
├── notebooks/
│   ├── 01_env_test.ipynb         # Environment validation
│   └── 02_training_analysis.ipynb # Results visualization
├── src/
│   ├── envs/
│   │   └── sumo_traffic_env.py   # Custom Gymnasium environment
│   ├── agents/
│   │   ├── train.py              # Training pipeline
│   │   └── evaluate.py           # Evaluation & comparison
│   └── api/
│       ├── main.py               # FastAPI application
│       └── schemas.py            # Pydantic request/response models
├── tests/
│   └── test_env.py               # Environment unit tests
├── config.yaml                   # Hyperparameters
├── Makefile                      # Developer commands
├── requirements.txt
├── experiments_log.md            # Experiment tracking
└── README.md
```

## Experiments Log

See [experiments_log.md](experiments_log.md) for detailed tracking of:
- Hyperparameter tuning decisions
- Failed approaches and lessons learned
- Reward function iterations

## Configuration

All hyperparameters are centralized in `config.yaml`:

```yaml
training:
  algorithm: PPO
  total_timesteps: 500_000
  learning_rate: 0.0003
  
environment:
  simulation_step: 5  # seconds per action
  max_episode_steps: 1000
```

## Key Features

1. **Custom Gymnasium Environment** - Real-time state extraction from SUMO via TraCI
2. **Production-Ready Inference** - ONNX model export for framework-agnostic deployment
3. **Comprehensive Evaluation** - Side-by-side RL vs. baseline comparison
4. **MLOps Best Practices** - W&B integration, CI/CD, Docker multi-stage builds

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **PPO over DQN** | Better sample efficiency for continuous control; more stable training |
| **ONNX export** | Framework-agnostic deployment; smaller inference footprint |
| **5-second action interval** | Balances responsiveness with realistic signal timing |
