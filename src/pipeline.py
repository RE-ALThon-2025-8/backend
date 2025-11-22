import asyncio
from typing import Optional

import numpy as np

from src.schemas import (
    ConcentrateFeatures,
    ObjectDetectionResult,
    FaceMeshResult,
    EmotionResult,
    SegmentResult,
)
from src.workers.object_detection import ObjectDetectionWorker
from src.workers.face_mesh import FaceMeshWorker
from src.workers.emotion import EmotionWorker
from src.workers.segment import SegmentWorker


class ConcentrationPipeline:
    """
    Orchestrates the image processing pipeline for concentration detection.

    Pipeline stages:
    1. Object Detection (sequential) - person/phone detection
    2. Face Mesh + Emotion + Segment (parallel) - if person detected in center
    """

    def __init__(self):
        # Initialize workers (singletons)
        self._object_detection = ObjectDetectionWorker()
        self._face_mesh = FaceMeshWorker()
        self._emotion = EmotionWorker()
        self._segment = SegmentWorker()

    async def process(self, image: np.ndarray) -> ConcentrateFeatures:
        """
        Process image through the concentration detection pipeline.

        Args:
            image: BGR image as numpy array

        Returns:
            ConcentrateFeatures with all detected features
        """
        features = ConcentrateFeatures()

        # Stage 1: Object Detection
        detection_result = await self._object_detection.submit(image)

        # Early exit if no person in center
        if not detection_result.person_detected or not detection_result.person_in_center:
            features.person_detected = detection_result.person_detected
            features.use_phone = detection_result.phone_detected
            return features

        # Person detected and centered
        features.person_detected = True
        features.use_phone = detection_result.phone_detected

        # Stage 2: Parallel processing of face mesh, emotion, and segmentation
        face_result, emotion_result, segment_result = await asyncio.gather(
            self._face_mesh.submit(image),
            self._emotion.submit(image),
            self._segment.submit(image),
        )

        # Apply face mesh results
        features.avg_ear = face_result.avg_ear
        features.face_occluded = face_result.face_occluded
        features.yawn = face_result.yawn

        # Apply emotion results
        features.emotion = emotion_result.emotion
        features.emotion_confidence = emotion_result.confidence

        # Apply segment results
        features.movement = segment_result.movement

        return features

    def reset_segment_state(self):
        """Reset segment worker state for new session"""
        self._segment.reset_previous_mask()

    def cleanup(self):
        """Cleanup all workers"""
        self._object_detection.cleanup()
        self._face_mesh.cleanup()
        self._emotion.cleanup()
        self._segment.cleanup()