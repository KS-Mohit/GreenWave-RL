"""
Pydantic Schemas for API Request/Response Models
"""

from typing import Optional
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    queue_north: int = Field(..., ge=0, le=50, description="Vehicles waiting N-S")
    queue_east: int = Field(..., ge=0, le=50, description="Vehicles waiting E-W")
    time_since_switch: int = Field(..., ge=0, le=300, description="Seconds since last switch")
    current_phase: Optional[int] = Field(default=0, ge=0, le=3, description="Current phase")


class PredictionResponse(BaseModel):
    action: int = Field(..., ge=0, le=1, description="0=keep, 1=switch")
    action_name: str = Field(..., description="Human-readable action")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence")
    inference_time_ms: float = Field(..., description="Inference time in ms")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    framework: str
    input_shape: list
    output_shape: list
    loaded_at: str