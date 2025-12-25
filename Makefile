.PHONY: help install train evaluate test lint format deploy clean

# Default target
help:
	@echo "============================================================"
	@echo "           Eco-Traffic RL - Available Commands              "
	@echo "============================================================"
	@echo "  make install    - Install all dependencies                "
	@echo "  make train      - Train the RL agent                      "
	@echo "  make evaluate   - Run evaluation (RL vs Baseline)         "
	@echo "  make test       - Run unit tests                          "
	@echo "  make lint       - Check code quality                      "
	@echo "  make format     - Format code with black                  "
	@echo "  make deploy     - Build and run Docker inference container"
	@echo "  make dashboard  - Launch Streamlit visualization          "
	@echo "  make clean      - Remove artifacts and cache              "
	@echo "============================================================"

# ============================================================================
# SETUP
# ============================================================================

install:
	@echo "Installing dependencies..."
	pip install --upgrade pip
	pip install -r requirements.txt
	pip install -r requirements-dev.txt
	@echo "Installation complete!"

# ============================================================================
# TRAINING & EVALUATION
# ============================================================================

train:
	@echo "Starting RL training..."
	python -m src.agents.train --config config.yaml
	@echo "Training complete! Model saved to models/"

train-quick:
	@echo "Quick training run (10k steps)..."
	python -m src.agents.train --config config.yaml --timesteps 10000

evaluate:
	@echo "Running evaluation..."
	python -m src.agents.evaluate --model models/ppo_traffic_v1.zip --episodes 100
	@echo "Evaluation complete!"

baseline:
	@echo "Running Fixed Timer baseline..."
	python -m src.agents.evaluate --baseline-only --episodes 100

compare:
	@echo "Generating comparison report..."
	python -m src.agents.evaluate --compare --output reports/

# ============================================================================
# TESTING & CODE QUALITY
# ============================================================================

test:
	@echo "Running tests..."
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	@echo "Checking code quality..."
	flake8 src/ tests/
	mypy src/ --ignore-missing-imports
	@echo "Lint passed!"

format:
	@echo "Formatting code..."
	black src/ tests/
	isort src/ tests/
	@echo "Formatting complete!"

# ============================================================================
# DEPLOYMENT
# ============================================================================

deploy:
	@echo "Building inference Docker image..."
	docker build -f docker/Dockerfile.inference -t eco-traffic:latest .
	@echo "Starting container on port 8000..."
	docker run -d -p 8000:8000 --name eco-traffic-api eco-traffic:latest
	@echo "API running at http://localhost:8000"
	@echo "Docs at http://localhost:8000/docs"

deploy-stop:
	@echo "Stopping inference container..."
	docker stop eco-traffic-api
	docker rm eco-traffic-api

export-onnx:
	@echo "Exporting model to ONNX..."
	python -m src.agents.export_onnx --input models/ppo_traffic_v1.zip --output models/traffic_agent.onnx
	@echo "ONNX model saved!"

# ============================================================================
# VISUALIZATION
# ============================================================================

dashboard:
	@echo "Launching Streamlit dashboard..."
	streamlit run streamlit_app.py

tensorboard:
	@echo "Launching TensorBoard..."
	tensorboard --logdir data/logs/

# ============================================================================
# UTILITIES
# ============================================================================

clean:
	@echo "Cleaning up..."
	rm -rf __pycache__ .pytest_cache .mypy_cache
	rm -rf src/__pycache__ tests/__pycache__
	rm -rf .coverage htmlcov/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Clean complete!"