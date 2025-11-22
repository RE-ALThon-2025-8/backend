import cv2
import numpy as np

from src.schemas import ObjectDetectionResult
from src.workers.base import BaseWorker


class ObjectDetectionWorker(BaseWorker[ObjectDetectionResult]):
    """
    Object detection worker for person and phone detection.
    Uses YOLO or MobileNet-SSD for detection.
    """

    # COCO class IDs
    PERSON_CLASS_ID = 0
    PHONE_CLASS_ID = 67  # cell phone

    def _initialize_model(self):
        """Initialize object detection model"""
        # Using OpenCV DNN with MobileNet-SSD as fallback
        # In production, replace with YOLO or other models
        try:
            # Try to load YOLO if available
            self._model = cv2.dnn.readNetFromDarknet(
                "models/yolov4-tiny.cfg",
                "models/yolov4-tiny.weights"
            )
            self._model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._use_yolo = True
            self._output_layers = self._model.getUnconnectedOutLayersNames()
        except Exception:
            # Fallback: use MediaPipe for person detection
            import mediapipe as mp
            self._mp_detection = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                min_detection_confidence=0.5,
            )
            self._use_yolo = False

        self._confidence_threshold = 0.5
        self._nms_threshold = 0.4

    def _process(self, image: np.ndarray) -> ObjectDetectionResult:
        """Detect person and phone in image"""
        height, width = image.shape[:2]
        center_x, center_y = width // 2, height // 2
        center_margin = 0.3  # 30% margin from center

        result = ObjectDetectionResult()

        if self._use_yolo:
            result = self._process_yolo(image, width, height, center_x, center_y, center_margin)
        else:
            result = self._process_mediapipe(image, width, height, center_x, center_y, center_margin)

        return result

    def _process_yolo(
        self, image: np.ndarray, width: int, height: int,
        center_x: int, center_y: int, center_margin: float
    ) -> ObjectDetectionResult:
        """Process with YOLO model"""
        result = ObjectDetectionResult()

        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
        self._model.setInput(blob)
        outputs = self._model.forward(self._output_layers)

        boxes = []
        confidences = []
        class_ids = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > self._confidence_threshold:
                    cx = int(detection[0] * width)
                    cy = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    x1 = int(cx - w / 2)
                    y1 = int(cy - h / 2)

                    boxes.append([x1, y1, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self._confidence_threshold, self._nms_threshold)

        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            class_id = class_ids[idx]
            box = boxes[idx]
            x1, y1, w, h = box
            x2, y2 = x1 + w, y1 + h
            bbox = (x1, y1, x2, y2)

            if class_id == self.PERSON_CLASS_ID:
                result.person_detected = True
                result.person_bbox = bbox

                # Check if person is in center
                person_cx = (x1 + x2) // 2
                person_cy = (y1 + y2) // 2

                if (abs(person_cx - center_x) < width * center_margin and
                    abs(person_cy - center_y) < height * center_margin):
                    result.person_in_center = True

            elif class_id == self.PHONE_CLASS_ID:
                result.phone_detected = True
                result.phone_bbox = bbox

        return result

    def _process_mediapipe(
        self, image: np.ndarray, width: int, height: int,
        center_x: int, center_y: int, center_margin: float
    ) -> ObjectDetectionResult:
        """Process with MediaPipe as fallback (person detection only)"""
        result = ObjectDetectionResult()

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_result = self._mp_detection.process(rgb_image)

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

        # Note: MediaPipe doesn't detect phones, would need separate model
        # For now, phone detection is disabled in fallback mode

        return result

    def cleanup(self):
        if hasattr(self, "_mp_detection") and self._mp_detection:
            self._mp_detection.close()