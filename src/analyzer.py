from collections import deque
from typing import Optional

from src.schemas import ConcentrateFeatures, ConcentrationScore


class ConcentrationAnalyzer:
    """
    Analyzes concentration based on rolling window of ConcentrateFeatures.
    Maintains a buffer of the last N frames for temporal analysis.
    """

    def __init__(self, buffer_size: int = 50):
        """
        Initialize analyzer with specified buffer size.

        Args:
            buffer_size: Number of frames to keep in rolling buffer (default: 50)
        """
        self._buffer_size = buffer_size
        self._features_buffer: deque[ConcentrateFeatures] = deque(maxlen=buffer_size)
        self._frame_count = 0

        # Thresholds for concentration scoring
        self._ear_threshold = 0.2  # Below this = eyes closed
        self._movement_threshold = 0.3  # Above this = significant movement
        self._occlusion_threshold = 0.3  # Above this = face significantly occluded

        # Weight factors for score calculation
        self._weights = {
            "presence": 0.25,
            "attention": 0.35,
            "behavior": 0.30,
            "emotion": 0.10,
        }

    def add_frame(self, features: ConcentrateFeatures) -> ConcentrationScore:
        """
        Add new frame features and calculate concentration score.

        Args:
            features: ConcentrateFeatures from current frame

        Returns:
            ConcentrationScore with current analysis
        """
        self._features_buffer.append(features)
        self._frame_count += 1

        return self.calculate_score()

    def calculate_score(self) -> ConcentrationScore:
        """Calculate concentration score from buffered features"""
        score = ConcentrationScore()

        if len(self._features_buffer) == 0:
            return score

        # Get recent features for analysis
        recent = list(self._features_buffer)
        n = len(recent)

        # 1. Presence Score (0-100): Person detected and centered
        presence_count = sum(1 for f in recent if f.person_detected)
        score.presence_score = (presence_count / n) * 100

        # 2. Attention Score (0-100): Eye openness and face visibility
        attention_scores = []
        for f in recent:
            if not f.person_detected:
                attention_scores.append(0)
                continue

            # EAR contribution (normalized to 0-1 range, higher = better)
            # Normal EAR is around 0.25-0.35
            ear_score = min(1.0, f.avg_ear / 0.3) if f.avg_ear > 0 else 0

            # Face occlusion contribution (inverted, lower = better)
            occlusion_score = 1.0 - f.face_occluded

            attention_scores.append((ear_score * 0.6 + occlusion_score * 0.4) * 100)

        score.attention_score = sum(attention_scores) / n if attention_scores else 0

        # 3. Behavior Score (0-100): No phone, no yawn, low movement
        behavior_scores = []
        phone_frames = 0
        yawn_frames = 0

        for f in recent:
            if not f.person_detected:
                behavior_scores.append(50)  # Neutral when not detected
                continue

            frame_score = 100

            # Phone usage penalty
            if f.use_phone:
                frame_score -= 50
                phone_frames += 1

            # Yawn penalty
            if f.yawn:
                frame_score -= 20
                yawn_frames += 1

            # Movement penalty (scaled by threshold)
            if f.movement > self._movement_threshold:
                movement_penalty = min(30, (f.movement - self._movement_threshold) * 100)
                frame_score -= movement_penalty

            behavior_scores.append(max(0, frame_score))

        score.behavior_score = sum(behavior_scores) / n if behavior_scores else 0

        # Set alert flags
        score.phone_usage_detected = phone_frames > n * 0.1  # >10% of frames
        score.drowsiness_detected = yawn_frames > n * 0.2  # >20% of frames

        # Calculate low EAR frames for drowsiness
        low_ear_count = sum(1 for f in recent if f.avg_ear < self._ear_threshold and f.person_detected)
        if low_ear_count > n * 0.3:  # >30% of frames with low EAR
            score.drowsiness_detected = True

        # Distraction: high movement or frequent non-presence
        high_movement_count = sum(1 for f in recent if f.movement > self._movement_threshold)
        score.distraction_detected = high_movement_count > n * 0.3 or presence_count < n * 0.7

        # 4. Final weighted score
        score.score = (
            score.presence_score * self._weights["presence"] +
            score.attention_score * self._weights["attention"] +
            score.behavior_score * self._weights["behavior"]
        )

        # Apply penalties for alerts
        if score.phone_usage_detected:
            score.score *= 0.7
        if score.drowsiness_detected:
            score.score *= 0.85
        if score.distraction_detected:
            score.score *= 0.9

        score.score = max(0, min(100, score.score))
        score.is_concentrated = score.score >= 60

        return score

    def get_frame_count(self) -> int:
        """Get total processed frame count"""
        return self._frame_count

    def get_buffer_size(self) -> int:
        """Get current buffer fill level"""
        return len(self._features_buffer)

    def reset(self):
        """Reset analyzer state for new session"""
        self._features_buffer.clear()
        self._frame_count = 0