import cv2
import numpy as np
import mediapipe as mp

from src.schemas import SegmentResult
from src.workers.base import BaseWorker


class SegmentWorker(BaseWorker[SegmentResult]):
    """
    Segmentation worker for person segmentation and movement detection.
    Uses MediaPipe Selfie Segmentation.
    """

    def _initialize_model(self):
        """Initialize segmentation model"""
        self._mp_selfie_segmentation = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=1  # 0: general, 1: landscape (faster)
        )
        self._previous_mask: np.ndarray | None = None
        self._mask_threshold = 0.5

    def _process(self, image: np.ndarray) -> SegmentResult:
        """Segment person and calculate movement"""
        result = SegmentResult()

        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_image.flags.writeable = False

        # Process segmentation
        mp_result = self._mp_selfie_segmentation.process(rgb_image)

        if mp_result.segmentation_mask is None:
            return result

        # Binarize mask
        mask = (mp_result.segmentation_mask > self._mask_threshold).astype(np.uint8)
        result.mask = mask

        # Calculate movement based on mask overlap with previous frame
        if self._previous_mask is not None and self._previous_mask.shape == mask.shape:
            result.movement = self._calculate_movement(self._previous_mask, mask)
        else:
            result.movement = 0.0

        # Store current mask for next frame comparison
        self._previous_mask = mask.copy()

        return result

    def _calculate_movement(self, prev_mask: np.ndarray, curr_mask: np.ndarray) -> float:
        """
        Calculate movement ratio based on mask overlap.
        Returns 0.0 (no movement) to 1.0 (complete change).
        """
        # Calculate intersection and union
        intersection = np.logical_and(prev_mask, curr_mask).sum()
        union = np.logical_or(prev_mask, curr_mask).sum()

        if union == 0:
            return 0.0

        # IoU (Intersection over Union)
        iou = intersection / union

        # Movement is inverse of IoU (1 - IoU)
        # High IoU = low movement, Low IoU = high movement
        movement = 1.0 - iou

        return float(movement)

    def reset_previous_mask(self):
        """Reset previous mask (call when starting new session)"""
        self._previous_mask = None

    def cleanup(self):
        if hasattr(self, "_mp_selfie_segmentation"):
            self._mp_selfie_segmentation.close()