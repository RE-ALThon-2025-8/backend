import cv2
import numpy as np
import asyncio
import threading
from queue import Queue
from typing import Optional
import uuid
import mediapipe as mp


class ImageProcessingWorker:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, 'initialized'):
            self.task_queue = Queue()
            self.results = {}
            self.results_lock = threading.Lock()
            self.worker_thread = threading.Thread(target=self._worker, daemon=True)
            self.worker_thread.start()
            self.initialized = True

    def _worker(self):
        """워커 스레드 - 하나만 실행됨"""
        while True:
            task_id, img, future = self.task_queue.get()

            try:
                mp_drawing = mp.solutions.drawing_utils
                mp_drawing_styles = mp.solutions.drawing_styles
                mp_face_mesh = mp.solutions.face_mesh

                # AI 처리
                with mp_face_mesh.FaceMesh(
                        max_num_faces=1,
                        refine_landmarks=True,  # 홍채 랜드마크 포함
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5
                ) as face_mesh:
                    # Flip for selfie view
                    frame = cv2.flip(img, 1)

                    # Convert BGR to RGB
                    frame.flags.writeable = False
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(rgb_frame)

                    # Draw face mesh
                    frame.flags.writeable = True
                    if results.multi_face_landmarks:
                        for face_landmarks in results.multi_face_landmarks:
                            # Tesselation (전체 메시)
                            mp_drawing.draw_landmarks(
                                image=frame,
                                landmark_list=face_landmarks,
                                connections=mp_face_mesh.FACEMESH_TESSELATION,
                                landmark_drawing_spec=None,
                                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                            )
                            # Contours (윤곽선)
                            mp_drawing.draw_landmarks(
                                image=frame,
                                landmark_list=face_landmarks,
                                connections=mp_face_mesh.FACEMESH_CONTOURS,
                                landmark_drawing_spec=None,
                                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
                            )
                            # Irises (홍채)
                            mp_drawing.draw_landmarks(
                                image=frame,
                                landmark_list=face_landmarks,
                                connections=mp_face_mesh.FACEMESH_IRISES,
                                landmark_drawing_spec=None,
                                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                            )

                            # Display landmark count
                            num_landmarks = len(face_landmarks.landmark)
                            cv2.putText(frame, f"Landmarks: {num_landmarks}", (10, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # 결과 저장
                with self.results_lock:
                    self.results[task_id] = {"status": "success", "result": frame}

                # asyncio.Future에 결과 설정
                future.get_loop().call_soon_threadsafe(future.set_result, frame)

            except Exception as e:
                with self.results_lock:
                    self.results[task_id] = {"status": "error", "error": str(e)}
                future.get_loop().call_soon_threadsafe(future.set_exception, e)

            finally:
                self.task_queue.task_done()

    async def submit_task(self, img: np.ndarray) -> np.ndarray:
        """비동기 태스크 제출"""
        task_id = str(uuid.uuid4())
        loop = asyncio.get_event_loop()
        future = loop.create_future()

        # 큐에 태스크 추가
        self.task_queue.put((task_id, img, future))

        # 결과 대기 (비동기)
        result = await future
        return result
