import cv2
import numpy as np

from src.schemas import ObjectDetectionResult
from src.workers.base import BaseWorker


class ObjectDetectionWorker(BaseWorker[ObjectDetectionResult]):
    """
    Object detection worker for person and phone detection.
    Uses MediaPipe Object Detection with EfficientDet-Lite2 model.
    """

    # COCO class labels for EfficientDet
    PERSON_LABEL = "person"
    PHONE_LABEL = "cell phone"

    def _initialize_model(self):
        """Initialize EfficientDet-Lite2 INT8 quantized object detection model"""
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        # Model path - INT8 quantized version for faster inference
        # Download: https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2_int8/int8/latest/efficientdet_lite2_int8.tflite
        model_path = "models/efficientdet_lite2_int8.tflite"

        try:
            # Create ObjectDetector with EfficientDet-Lite2
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.ObjectDetectorOptions(
                base_options=base_options,
                max_results=10,
                score_threshold=0.5,
                running_mode=vision.RunningMode.IMAGE
            )
            self._detector = vision.ObjectDetector.create_from_options(options)
            self._use_efficientdet = True
            print(f"[ObjectDetectionWorker] EfficientDet-Lite2 loaded from {model_path}")

        except Exception as e:
            print(f"[ObjectDetectionWorker] Failed to load EfficientDet: {e}")
            print("[ObjectDetectionWorker] Falling back to MediaPipe Holistic")
            # Fallback: use MediaPipe Holistic for person detection
            self._mp_holistic = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                min_detection_confidence=0.5,
            )
            self._use_efficientdet = False

        self._confidence_threshold = 0.5

    def _process(self, image: np.ndarray) -> ObjectDetectionResult:
        """Detect person and phone in image"""
        height, width = image.shape[:2]
        center_x, center_y = width // 2, height // 2
        center_margin = 0.3  # 30% margin from center

        if self._use_efficientdet:
            return self._process_efficientdet(image, width, height, center_x, center_y, center_margin)
        else:
            return self._process_mediapipe_fallback(image, width, height, center_x, center_y, center_margin)

    def _process_efficientdet(
        self, image: np.ndarray, width: int, height: int,
        center_x: int, center_y: int, center_margin: float
    ) -> ObjectDetectionResult:
        """Process with EfficientDet-Lite2 model"""
        import mediapipe as mp

        result = ObjectDetectionResult()

        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        # Run detection
        detection_result = self._detector.detect(mp_image)

        for detection in detection_result.detections:
            # Get category name and confidence
            category = detection.categories[0]
            label = category.category_name.lower()
            confidence = category.score

            if confidence < self._confidence_threshold:
                continue

            # Get bounding box
            bbox = detection.bounding_box
            x1 = bbox.origin_x
            y1 = bbox.origin_y
            x2 = x1 + bbox.width
            y2 = y1 + bbox.height

            if label == self.PERSON_LABEL:
                result.person_detected = True
                result.person_bbox = (x1, y1, x2, y2)

                # Check if person is in center
                person_cx = (x1 + x2) // 2
                person_cy = (y1 + y2) // 2

                if (abs(person_cx - center_x) < width * center_margin and
                    abs(person_cy - center_y) < height * center_margin):
                    result.person_in_center = True

            elif label == self.PHONE_LABEL:
                result.phone_detected = True
                result.phone_bbox = (x1, y1, x2, y2)

        return result

    def _process_mediapipe_fallback(
        self, image: np.ndarray, width: int, height: int,
        center_x: int, center_y: int, center_margin: float
    ) -> ObjectDetectionResult:
        """Process with MediaPipe Holistic as fallback (person detection only)"""
        result = ObjectDetectionResult()

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_result = self._mp_holistic.process(rgb_image)

        # If pose landmarks detected, person is present
        if mp_result.pose_landmarks:
            result.person_detected = True

            # Get nose landmark as center reference
            nose = mp_result.pose_landmarks.landmark[0]
            nose_x = int(nose.x * width)
            nose_y = int(nose.y * height)

            if (abs(nose_x - center_x) < width * center_margin and
                abs(nose_y - center_y) < height * center_margin):
                result.person_in_center = True

        # Note: MediaPipe Holistic doesn't detect phones
        # Phone detection is disabled in fallback mode

        return result

    def cleanup(self):
        """Cleanup resources"""
        if hasattr(self, "_detector") and self._detector:
            self._detector.close()
        if hasattr(self, "_mp_holistic") and self._mp_holistic:
            self._mp_holistic.close()