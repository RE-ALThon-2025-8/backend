import logging
from collections import deque

from src.schemas import ConcentrateFeatures, ConcentrateResponse, ConcentrationStatus

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Console handler with formatting
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        '%(asctime)s [%(name)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


class ConcentrationAnalyzer:
    """
    Analyzes concentration based on rolling window of ConcentrateFeatures.
    Maintains a buffer of the last N frames for temporal analysis.

    Status priority (highest to lowest):
    1. away - 사람이 감지되지 않음
    2. distracted - 핸드폰 사용 중
    3. sleepy - 졸림 (눈 감김, 하품, 얼굴 가림)
    4. spacing_out - 멍때림 (움직임 없음)
    5. concentrated - 집중 중
    """

    # Thresholds
    SPACING_OUT_THRESHOLD = 0.5  # spacing_out_score > 1.5 이면 멍때림
    SLEEPY_THRESHOLD = 0.5       # sleepy_score > 0.5 이면 졸림
    MOVEMENT_LOW_BOUND = 0.98    # movement가 0.98~1.0 이면 거의 움직임 없음

    def __init__(self, buffer_size: int = 50):
        """
        Initialize analyzer with specified buffer size.

        Args:
            buffer_size: Number of frames to keep in rolling buffer (default: 50)
        """
        self._buffer_size = buffer_size
        self._features_buffer: deque[ConcentrateFeatures] = deque(maxlen=buffer_size)
        self._frame_count = 0
        logger.info(f"ConcentrationAnalyzer initialized with buffer_size={buffer_size}")

    def add_frame(self, features: ConcentrateFeatures) -> ConcentrateResponse:
        """
        Add new frame features and calculate concentration result.

        Args:
            features: ConcentrateFeatures from current frame

        Returns:
            ConcentrateResponse with is_concentrated and status
        """
        self._features_buffer.append(features)
        self._frame_count += 1

        return self.calculate_result()

    def calculate_result(self) -> ConcentrateResponse:
        """
        Calculate concentration result from buffered features.

        Returns:
            ConcentrateResponse with status determination
        """
        if len(self._features_buffer) == 0:
            logger.warning("Empty buffer, returning AWAY status")
            return ConcentrateResponse(
                is_concentrated=False,
                status=ConcentrationStatus.AWAY
            )

        recent = list(self._features_buffer)
        n = len(recent)
        current = recent[-1]  # 현재 프레임

        # Log current frame features
        logger.debug(
            f"Frame #{self._frame_count} | "
            f"person={current.person_detected}, phone={current.use_phone}, "
            f"ear={current.avg_ear:.3f}, occluded={current.face_occluded:.3f}, "
            f"yawn={current.yawn}, movement={current.movement:.3f}"
        )

        # 1. Check AWAY (자리비움) - person_detected = False
        if not current.person_detected:
            logger.info(f"[AWAY] Person not detected")
            return ConcentrateResponse(
                is_concentrated=False,
                status=ConcentrationStatus.AWAY
            )

        # 2. Check DISTRACTED (딴짓) - use_phone = True
        if current.use_phone:
            logger.info(f"[DISTRACTED] Phone usage detected")
            return ConcentrateResponse(
                is_concentrated=False,
                status=ConcentrationStatus.DISTRACTED
            )

        # 3. Calculate SLEEPY score (졸림)
        # sleepy_score = face_occluded * 0.2 + (yawn in 50 frames) * 0.1 + (1 - avg_ear)
        # yawn_count = sum(1 for f in recent if f.yawn)
        # yawn_ratio = yawn_count / n  # 50프레임 중 하품 비율
        is_yawned = any(f.yawn for f in recent)
        resent_ear = [f.avg_ear for f in recent[-20:]]
        recent_ear_sum = sum(1 - f for f in resent_ear) / 20

        sleepy_score = (
            current.face_occluded * 0.2 +
            (0.5 if current.yawn else 0.0) +
            recent_ear_sum * 0.6
        )

        logger.debug(
            f"[SLEEPY] score={sleepy_score:.3f} (threshold={self.SLEEPY_THRESHOLD}) | "
            f"face_occluded={current.face_occluded:.3f}*0.2={current.face_occluded*0.2:.3f}, "
            f"is_yawned=is_yawned "
            f"(recent_ear_sum)={recent_ear_sum:.3f}"
        )

        if sleepy_score > self.SLEEPY_THRESHOLD:
            logger.info(f"[SLEEPY] Score {sleepy_score:.3f} > threshold {self.SLEEPY_THRESHOLD}")
            return ConcentrateResponse(
                is_concentrated=False,
                status=ConcentrationStatus.SLEEPY
            )

        # 4. Calculate SPACING_OUT score (멍때림)
        # movement가 낮을수록 (0에 가까울수록) 움직임이 없음
        stillness_values = [1 - f.movement for f in recent]
        avg_stillness = sum(stillness_values) / n

        # 다섯번 연속으로 stillness가 같은 경우를 찾아줘
        run = 1
        TOL = 1e-3  # 부동소수 허용오차
        has_5_consecutive_stillness = False
        for i in range(1, n):
            if abs(stillness_values[i] - stillness_values[i - 1]) <= TOL:
                run += 1
                if run >= 12:
                    has_5_consecutive_stillness = True
                    break
            else:
                run = 1

        logger.debug(
            f"[SPACING_OUT] avg_stillness={avg_stillness:.3f}, has_5_consecutive_stillness={has_5_consecutive_stillness} | "
            f"movement={current.movement:.3f}, threshold={self.SPACING_OUT_THRESHOLD}"
        )

        if has_5_consecutive_stillness:
            return ConcentrateResponse(
                is_concentrated=False,
                status=ConcentrationStatus.SPACING_OUT
            )

        # 5. Default: CONCENTRATED (집중 중)
        logger.debug(f"[CONCENTRATED] All checks passed")
        return ConcentrateResponse(
            is_concentrated=True,
            status=ConcentrationStatus.CONCENTRATED
        )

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
        logger.info("Analyzer state reset")