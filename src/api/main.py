"""
FastAPI Inference API for Traffic Signal Control
"""

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import uvicorn
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import HealthResponse, ModelInfo, PredictionRequest, PredictionResponse


model_session: Optional[ort.InferenceSession] = None
model_info: Optional[ModelInfo] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_session, model_info
    
    model_path = os.getenv("MODEL_PATH", "models/traffic_agent.onnx")
    
    print(f"Loading model from {model_path}...")
    
    try:
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        model_session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])
        
        model_info = ModelInfo(
            model_name="traffic_agent",
            model_version="1.0.0",
            framework="ONNX",
            input_shape=[1, 4],
            output_shape=[1, 2],
            loaded_at=datetime.utcnow().isoformat(),
        )
        
        print("Model loaded successfully!")
        
    except Exception as e:
        print(f"Failed to load model: {e}")
        model_session = None
    
    yield
    
    print("Shutting down...")
    model_session = None


app = FastAPI(
    title="Eco-Traffic RL API",
    description="Real-time traffic signal optimization using reinforcement learning",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"name": "Eco-Traffic RL API", "version": "1.0.0", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if model_session is not None else "unhealthy",
        model_loaded=model_session is not None,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    if model_info is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model_info


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model_session is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    observation = np.array([[
        min(request.queue_north, 30) / 30.0,
        min(request.queue_east, 30) / 30.0,
        min(request.time_since_switch, 120) / 120.0,
        request.current_phase / 3.0 if request.current_phase else 0.0,
    ]], dtype=np.float32)
    
    input_name = model_session.get_inputs()[0].name
    output_name = model_session.get_outputs()[0].name
    
    try:
        outputs = model_session.run([output_name], {input_name: observation})
        action_probs = outputs[0][0]
        action = int(np.argmax(action_probs))
        confidence = float(np.max(action_probs))
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
    
    inference_time = (time.time() - start_time) * 1000
    
    return PredictionResponse(
        action=action,
        action_name="SWITCH_PHASE" if action == 1 else "KEEP_PHASE",
        confidence=confidence,
        inference_time_ms=round(inference_time, 2),
    )


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)