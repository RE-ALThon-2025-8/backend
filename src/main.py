from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
import cv2
import io
import json
import numpy as np
from PIL import Image

from src.pipeline import ConcentrationPipeline
from src.analyzer import ConcentrationAnalyzer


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


@app.websocket("/ws/concentrate")
async def websocket_concentrate_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time concentration detection.

    Protocol:
    - Client sends: binary image data (JPEG/PNG bytes)
    - Server responds: JSON with ConcentrateResponse

    Response format:
    {
        "is_concentrated": bool,
        "status": "concentrated" | "spacing_out" | "sleepy" | "distracted" | "away"
    }
    """
    analyzer = await manager.connect(websocket)
    pipeline.reset_segment_state()

    try:
        while True:
            # Receive binary image data from client
            data = await websocket.receive_bytes()

            # Decode image from bytes
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await manager.send_json({"error": "Invalid image data"}, websocket)
                continue

            # Process through concentration pipeline
            features = await pipeline.process(frame)

            # Analyze and get concentration result
            result = analyzer.add_frame(features)

            # Send response
            await manager.send_json(result.model_dump(), websocket)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print(f"Client disconnected. Total frames processed: {analyzer.get_frame_count()}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    pipeline.cleanup()