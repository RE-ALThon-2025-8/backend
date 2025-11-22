import cv2
import numpy as np

from src.schemas import EmotionResult
from src.workers.base import BaseWorker


class EmotionWorker(BaseWorker[EmotionResult]):
    """
    Emotion detection worker.
    Uses FER (Facial Expression Recognition) or similar model.
    """

    EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    def _initialize_model(self):
        """Initialize emotion detection model"""
        try:
            # Try to use deepface or fer library
            from fer import FER
            self._detector = FER(mtcnn=False)  # Use OpenCV cascade for speed
            self._use_fer = True
        except ImportError:
            # Fallback: simple heuristic based approach
            self._use_fer = False
            self._face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    def _process(self, image: np.ndarray) -> EmotionResult:
        """Detect emotion from face in image"""
        result = EmotionResult()

        if self._use_fer:
            result = self._process_fer(image)
        else:
            result = self._process_fallback(image)

        return result

    def _process_fer(self, image: np.ndarray) -> EmotionResult:
        """Process with FER library"""
        result = EmotionResult()

        try:
            emotions = self._detector.detect_emotions(image)

            if emotions and len(emotions) > 0:
                # Get the first (largest) face
                face_emotions = emotions[0].get("emotions", {})

                if face_emotions:
                    # Find dominant emotion
                    dominant = max(face_emotions, key=face_emotions.get)
                    result.emotion = dominant
                    result.confidence = face_emotions[dominant]

        except Exception:
            pass

        return result

    def _process_fallback(self, image: np.ndarray) -> EmotionResult:
        """
        Fallback when FER is not available.
        Returns neutral with face detection confidence.
        """
        result = EmotionResult()
        result.emotion = "neutral"

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            result.confidence = 0.5  # Default confidence for fallback
        else:
            result.confidence = 0.0

        return result