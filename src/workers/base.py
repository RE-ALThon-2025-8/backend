import asyncio
import threading
import uuid
from abc import ABC, abstractmethod
from queue import Queue
from typing import Any, Generic, TypeVar

import numpy as np

T = TypeVar("T")


class BaseWorker(ABC, Generic[T]):
    """
    Thread-safe async worker base class.
    Each worker processes tasks in a dedicated thread while providing async interface.
    Implements singleton pattern per worker type.
    """

    _instances: dict = {}
    _lock = threading.Lock()

    def __new__(cls):
        if cls not in cls._instances:
            with cls._lock:
                if cls not in cls._instances:
                    instance = super().__new__(cls)
                    cls._instances[cls] = instance
        return cls._instances[cls]

    def __init__(self):
        if hasattr(self, "_initialized"):
            return

        self._task_queue: Queue = Queue(maxsize=30)
        self._results: dict = {}
        self._results_lock = threading.Lock()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        self._initialized = True

        # Initialize model in worker thread
        self._model_ready = threading.Event()
        self._task_queue.put(("__init__", None, None))
        self._model_ready.wait(timeout=30)

    def _worker_loop(self):
        """Worker thread main loop"""
        while True:
            task_id, data, future = self._task_queue.get()

            try:
                if task_id == "__init__":
                    self._initialize_model()
                    self._model_ready.set()
                else:
                    result = self._process(data)

                    with self._results_lock:
                        self._results[task_id] = {"status": "success", "result": result}

                    if future is not None:
                        future.get_loop().call_soon_threadsafe(future.set_result, result)

            except Exception as e:
                if task_id != "__init__":
                    with self._results_lock:
                        self._results[task_id] = {"status": "error", "error": str(e)}

                    if future is not None:
                        future.get_loop().call_soon_threadsafe(future.set_exception, e)
                else:
                    print(f"[{self.__class__.__name__}] Model initialization failed: {e}")
                    self._model_ready.set()

            finally:
                self._task_queue.task_done()

    @abstractmethod
    def _initialize_model(self) -> None:
        """Initialize ML model. Called once in worker thread."""
        pass

    @abstractmethod
    def _process(self, image: np.ndarray) -> T:
        """Process image and return result. Runs in worker thread."""
        pass

    async def submit(self, image: np.ndarray) -> T:
        """Submit task asynchronously and wait for result"""
        task_id = str(uuid.uuid4())
        loop = asyncio.get_event_loop()
        future = loop.create_future()

        self._task_queue.put((task_id, image, future))

        result = await future
        return result

    def cleanup(self) -> None:
        """Cleanup resources. Override if needed."""
        pass