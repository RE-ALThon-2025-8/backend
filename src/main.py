from fastapi import FastAPI, UploadFile, File, Depends, WebSocket, WebSocketDisconnect
import cv2
import io
import numpy as np
from PIL import Image
from starlette.responses import Response

from src.worker import ImageProcessingWorker

app = FastAPI()

worker = ImageProcessingWorker()

@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.post("/concentrate-rate")
async def concentrate( frame: UploadFile = File(...)):
    contents = await frame.read()
    image = Image.open(io.BytesIO(contents))

    # Convert PIL image to OpenCV format
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    result_image = await worker.submit_task(image)
    _, encoded = cv2.imencode('.jpg', result_image)
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


# WebSocket Connection Manager
class ConnectionManager:
    """Manages active WebSocket connections"""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_bytes(self, data: bytes, websocket: WebSocket):
        await websocket.send_bytes(data)

    async def send_json(self, data: dict, websocket: WebSocket):
        await websocket.send_json(data)


manager = ConnectionManager()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time face mesh processing.

    Protocol:
    - Client sends: binary image data (JPEG/PNG bytes)
    - Server responds: processed image as binary (JPEG)

    Usage:
        ws = websocket.connect("ws://localhost:8000/ws")
        ws.send(image_bytes)
        processed_image = ws.recv()
    """
    await manager.connect(websocket)

    try:
        local_session_data = {}
        while True:
            # Receive binary image data from client
            data = await websocket.receive_bytes()

            # Decode image from bytes
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await manager.send_json({"error": "Invalid image data"}, websocket)
                continue

            # Process frame with MediaPipe face mesh
            # processed_frame = pipeline.process(frame)
            processed_frame =worker.submit_task(frame)

            # Encode processed frame as JPEG
            _, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])

            # Send processed image back to client
            await manager.send_bytes(buffer.tobytes(), websocket)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print("Client disconnected")