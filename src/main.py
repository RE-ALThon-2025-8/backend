from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
import cv2
import io
import numpy as np
from PIL import Image
from starlette.responses import Response

from src.pipeline import ConcentrationPipeline
from src.analyzer import ConcentrationAnalyzer
from src.schemas import ConcentrateResponse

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
    score = analyzer.add_frame(features)

    return ConcentrateResponse(
        features=features,
        concentration=score,
        frame_count=1,
    )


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
        await websocket.send_json(data)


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
        "features": {
            "person_detected": bool,
            "use_phone": bool,
            "avg_ear": float,
            "face_occluded": float,
            "yawn": bool,
            "movement": float,
            "emotion": str,
            "emotion_confidence": float
        },
        "concentration": {
            "score": float (0-100),
            "is_concentrated": bool,
            "presence_score": float,
            "attention_score": float,
            "behavior_score": float,
            "phone_usage_detected": bool,
            "drowsiness_detected": bool,
            "distraction_detected": bool
        },
        "frame_count": int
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

            # Analyze and get concentration score
            score = analyzer.add_frame(features)

            # Send response
            response = ConcentrateResponse(
                features=features,
                concentration=score,
                frame_count=analyzer.get_frame_count(),
            )

            await manager.send_json(response.model_dump(), websocket)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print(f"Client disconnected. Total frames processed: {analyzer.get_frame_count()}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    pipeline.cleanup()