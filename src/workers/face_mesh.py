import cv2
import numpy as np
import mediapipe as mp

from src.schemas import FaceMeshResult
from src.workers.base import BaseWorker


class FaceMeshWorker(BaseWorker[FaceMeshResult]):
    """
    Face mesh worker for facial landmark detection.
    Computes: Eye Aspect Ratio (EAR), face occlusion, yawn detection.
    """

    # MediaPipe Face Mesh landmark indices
    # Left eye landmarks
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    # Right eye landmarks
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    # Mouth landmarks for yawn detection
    MOUTH_OUTER_INDICES = [61, 291, 0, 17]  # left, right, top, bottom
    MOUTH_INNER_INDICES = [78, 308, 13, 14]  # inner corners

    # Expected landmark count for full face mesh
    EXPECTED_LANDMARKS = 468

    def _initialize_model(self):
        """Initialize MediaPipe Face Mesh"""
        self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _process(self, image: np.ndarray) -> FaceMeshResult:
        """Process image for face mesh analysis"""
        result = FaceMeshResult()

        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_image.flags.writeable = False

        # Process with MediaPipe
        mp_result = self._mp_face_mesh.process(rgb_image)

        if not mp_result.multi_face_landmarks:
            result.face_occluded = 1.0  # No face detected = fully occluded
            return result

        face_landmarks = mp_result.multi_face_landmarks[0]
        landmarks = face_landmarks.landmark
        result.landmark_count = len(landmarks)

        # Convert to numpy array for calculations
        h, w = image.shape[:2]
        landmarks_np = np.array([
            [lm.x * w, lm.y * h, lm.z * w]
            for lm in landmarks
        ])
        result.landmarks = landmarks_np

        # Calculate face occlusion ratio
        result.face_occluded = self._calculate_occlusion(result.landmark_count)

        # Calculate Eye Aspect Ratio
        result.avg_ear = self._calculate_ear(landmarks_np)

        # Detect yawn
        result.yawn = self._detect_yawn(landmarks_np)

        return result

    def _calculate_occlusion(self, landmark_count: int) -> float:
        """Calculate face occlusion based on detected landmarks"""
        if landmark_count >= self.EXPECTED_LANDMARKS:
            return 0.0
        return 1.0 - (landmark_count / self.EXPECTED_LANDMARKS)

    def _calculate_ear(self, landmarks: np.ndarray) -> float:
        """
        Calculate Eye Aspect Ratio (EAR).
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        Lower EAR = more closed eyes
        """
        def eye_ear(eye_indices):
            try:
                p1 = landmarks[eye_indices[0]][:2]
                p2 = landmarks[eye_indices[1]][:2]
                p3 = landmarks[eye_indices[2]][:2]
                p4 = landmarks[eye_indices[3]][:2]
                p5 = landmarks[eye_indices[4]][:2]
                p6 = landmarks[eye_indices[5]][:2]

                # Vertical distances
                v1 = np.linalg.norm(p2 - p6)
                v2 = np.linalg.norm(p3 - p5)

                # Horizontal distance
                h = np.linalg.norm(p1 - p4)

                if h == 0:
                    return 0.0

                return (v1 + v2) / (2.0 * h)
            except (IndexError, ValueError):
                return 0.3  # Default value

        left_ear = eye_ear(self.LEFT_EYE_INDICES)
        right_ear = eye_ear(self.RIGHT_EYE_INDICES)

        return (left_ear + right_ear) / 2.0

    def _detect_yawn(self, landmarks: np.ndarray) -> bool:
        """
        Detect yawn based on mouth openness.
        Yawn is detected when mouth height / width ratio exceeds threshold.
        """
        try:
            # Outer mouth points
            left = landmarks[61][:2]
            right = landmarks[291][:2]
            top = landmarks[0][:2]
            bottom = landmarks[17][:2]

            # Inner mouth for more accurate measurement
            inner_top = landmarks[13][:2]
            inner_bottom = landmarks[14][:2]

            # Calculate mouth dimensions
            mouth_width = np.linalg.norm(left - right)
            mouth_height = np.linalg.norm(inner_top - inner_bottom)

            if mouth_width == 0:
                return False

            mouth_ratio = mouth_height / mouth_width

            # Yawn threshold (typically > 0.5-0.6 indicates yawn)
            return mouth_ratio > 0.55

        except (IndexError, ValueError):
            return False

    def cleanup(self):
        if hasattr(self, "_mp_face_mesh"):
            self._mp_face_mesh.close()