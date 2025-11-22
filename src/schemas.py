from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydantic import BaseModel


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


class ConcentrationScore(BaseModel):
    """Final concentration score with breakdown"""
    score: float = 0.0  # 0-100
    is_concentrated: bool = False
    presence_score: float = 0.0
    attention_score: float = 0.0
    behavior_score: float = 0.0
    phone_usage_detected: bool = False
    drowsiness_detected: bool = False
    distraction_detected: bool = False


class ConcentrateResponse(BaseModel):
    """WebSocket response model"""
    features: ConcentrateFeatures
    concentration: ConcentrationScore
    frame_count: int = 0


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