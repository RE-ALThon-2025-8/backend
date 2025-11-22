from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
import base64
import cv2
import io
import json
import time
import numpy as np
from PIL import Image

from src.pipeline import ConcentrationPipeline
from src.analyzer import ConcentrationAnalyzer
from src.schemas import ConcentrationStatus

# Event cooldown settings (in seconds)
EVENT_COOLDOWN_SECONDS = 120  # 2 minutes


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types"""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

app = FastAPI()

# Global pipeline instance
pipeline = ConcentrationPipeline()


@app.get("/")
async def root():
    return {"message": "Concentration Detection API"}


@app.post("/concentrate-rate")
async def concentrate(frame: UploadFile = File(...)):
    """Single frame concentration analysis"""
    contents = await frame.read()
    image = Image.open(io.BytesIO(contents))

    # Convert PIL image to OpenCV format
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Process through pipeline
    features = await pipeline.process(image)

    # Single frame analysis
    analyzer = ConcentrationAnalyzer(buffer_size=1)
    result = analyzer.add_frame(features)

    return result


# WebSocket Connection Manager
class ConnectionManager:
    """Manages active WebSocket connections with their analyzers"""

    def __init__(self):
        self.active_connections: dict[WebSocket, ConcentrationAnalyzer] = {}

    async def connect(self, websocket: WebSocket) -> ConcentrationAnalyzer:
        await websocket.accept()
        analyzer = ConcentrationAnalyzer(buffer_size=50)
        self.active_connections[websocket] = analyzer
        return analyzer

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            del self.active_connections[websocket]

    def get_analyzer(self, websocket: WebSocket) -> ConcentrationAnalyzer | None:
        return self.active_connections.get(websocket)

    async def send_json(self, data: dict, websocket: WebSocket):
        # Use custom encoder to handle numpy types
        text = json.dumps(data, cls=NumpyJSONEncoder)
        await websocket.send_text(text)


manager = ConnectionManager()


def decode_base64_image(data_url: str) -> np.ndarray | None:
    """
    Decode base64 data URL to OpenCV image.

    Args:
        data_url: Base64 encoded image (e.g., "data:image/jpeg;base64,/9j/4AAQ...")

    Returns:
        OpenCV BGR image or None if decoding fails
    """
    try:
        # Remove data URL prefix if present
        # Format: "data:image/jpeg;base64,<base64_data>"
        if "," in data_url:
            base64_data = data_url.split(",", 1)[1]
        else:
            base64_data = data_url

        # Decode base64 to bytes
        image_bytes = base64.b64decode(base64_data)

        # Convert to numpy array and decode
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        return frame
    except Exception:
        return None


@app.websocket("/ws/concentrate")
async def websocket_concentrate_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time concentration detection.

    Protocol:
    - Client sends: Base64 encoded image (data:image/jpeg;base64,...)
    - Server responds: JSON with ConcentrateResponse (only when not concentrated, with 2min cooldown per status)

    Response format:
    {
        "is_concentrated": bool,
        "status": "concentrated" | "spacing_out" | "sleepy" | "distracted" | "away"
    }
    """
    analyzer = await manager.connect(websocket)
    pipeline.reset_segment_state()
    print("websocket_concentrate_endpoint: Client connected")

    # Track last event time per status type
    last_event_time: dict[ConcentrationStatus, float] = {}

    try:
        while True:
            # Receive base64 encoded image from client
            data = await websocket.receive_text()

            # Decode base64 image
            frame = decode_base64_image(data)

            if frame is None:
                await manager.send_json({"error": "Invalid image data"}, websocket)
                continue

            # Process through concentration pipeline
            features = await pipeline.process(frame)

            # Analyze and get concentration result
            result = analyzer.add_frame(features)

            # Only send events when NOT concentrated (is_concentrated = False)
            if not result.is_concentrated:
                current_time = time.time()
                status = result.status

                # Check if cooldown has passed for this status
                last_time = last_event_time.get(status, 0)
                time_since_last = current_time - last_time

                if time_since_last >= EVENT_COOLDOWN_SECONDS:
                    # Cooldown passed, send event and update timestamp
                    last_event_time[status] = current_time
                    await manager.send_json(result.model_dump(), websocket)
                    print(f"[EVENT] Sent {status.value} event (cooldown: {EVENT_COOLDOWN_SECONDS}s)")
                # else: skip sending, cooldown not passed

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print(f"Client disconnected. Total frames processed: {analyzer.get_frame_count()}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    pipeline.cleanup()