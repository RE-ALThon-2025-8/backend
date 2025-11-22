from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, field_validator


# === Enums ===

class ConcentrationStatus(str, Enum):
    """Concentration status types"""
    CONCENTRATED = "concentrated"  # 집중 중
    SPACING_OUT = "spacing_out"    # 멍때림
    SLEEPY = "sleepy"              # 졸림
    DISTRACTED = "distracted"      # 딴짓 (핸드폰)
    AWAY = "away"                  # 자리비움


# === Pydantic Models (API) ===

class ConcentrateFeatures(BaseModel):
    """Single frame concentration features for API response"""
    person_detected: bool = False
    use_phone: bool = False
    avg_ear: float = 0.0  # Eye Aspect Ratio (0-1)
    face_occluded: float = 0.0  # Face occlusion ratio (0-1)
    yawn: bool = False
    movement: float = 0.0  # Movement ratio (0-1)
    emotion: str = "neutral"
    emotion_confidence: float = 0.0

    @field_validator("*", mode="before")
    @classmethod
    def convert_numpy_types(cls, v: Any) -> Any:
        """Convert numpy types to Python native types for JSON serialization"""
        if isinstance(v, (np.bool_, np.integer)):
            return bool(v) if isinstance(v, np.bool_) else int(v)
        if isinstance(v, np.floating):
            return float(v)
        return v


class ConcentrationResult(BaseModel):
    """Final concentration analysis result"""
    is_concentrated: bool = False
    status: ConcentrationStatus = ConcentrationStatus.CONCENTRATED

    # Debug scores (optional, for debugging)
    spacing_out_score: float = 0.0
    sleepy_score: float = 0.0


class ConcentrateResponse(BaseModel):
    """WebSocket response model"""
    is_concentrated: bool = False
    status: ConcentrationStatus = ConcentrationStatus.CONCENTRATED


# === Internal Dataclasses ===

@dataclass
class ObjectDetectionResult:
    """Object detection stage result"""
    person_detected: bool = False
    person_bbox: Optional[tuple] = None  # (x1, y1, x2, y2)
    person_in_center: bool = False
    phone_detected: bool = False
    phone_bbox: Optional[tuple] = None


@dataclass
class FaceMeshResult:
    """Face mesh processing result"""
    landmarks: Optional[np.ndarray] = None
    avg_ear: float = 0.0
    face_occluded: float = 0.0
    yawn: bool = False
    landmark_count: int = 0


@dataclass
class SegmentResult:
    """Segmentation result"""
    mask: Optional[np.ndarray] = None
    movement: float = 0.0


@dataclass
class EmotionResult:
    """Emotion detection result"""
    emotion: str = "neutral"
    confidence: float = 0.0