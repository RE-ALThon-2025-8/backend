"""
WebSocket client test script for concentration detection.
Captures webcam frames and sends them to the server via WebSocket.

Usage:
    python tests/test_websocket_client.py [--url ws://localhost:8000/ws/concentrate]
"""

import argparse
import asyncio
import base64
import json
import time

import cv2
import numpy as np
import websockets


# Status colors (BGR)
STATUS_COLORS = {
    "concentrated": (0, 255, 0),    # Green
    "spacing_out": (0, 165, 255),   # Orange
    "sleepy": (0, 0, 255),          # Red
    "distracted": (255, 0, 255),    # Magenta
    "away": (128, 128, 128),        # Gray
}

STATUS_LABELS = {
    "concentrated": "FOCUSED",
    "spacing_out": "SPACING OUT",
    "sleepy": "SLEEPY",
    "distracted": "DISTRACTED",
    "away": "AWAY",
}


class ConcentrationTestClient:
    """WebSocket client for testing concentration detection"""

    def __init__(self, url: str = "ws://localhost:8000/ws/concentrate"):
        self.url = url
        self.running = False
        self.frame_count = 0
        self.start_time = None

        # Display settings
        self.window_name = "Concentration Test"
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    async def run(self):
        """Main run loop"""
        print(f"Connecting to {self.url}...")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        try:
            async with websockets.connect(self.url) as ws:
                print("Connected! Press 'q' to quit.")
                self.running = True
                self.start_time = time.time()

                while self.running:
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Could not read frame")
                        break

                    # Encode frame as JPEG and convert to base64
                    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    base64_data = base64.b64encode(buffer).decode('utf-8')
                    data_url = f"data:image/jpeg;base64,{base64_data}"

                    # Send to server as base64 text
                    await ws.send(data_url)

                    # Receive response
                    try:
                        response = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        data = json.loads(response)

                        # Draw results on frame
                        display_frame = self._draw_results(frame, data)

                    except asyncio.TimeoutError:
                        display_frame = frame.copy()
                        cv2.putText(display_frame, "Timeout waiting for response",
                                    (10, 30), self.font, 0.7, (0, 0, 255), 2)
                    except json.JSONDecodeError:
                        display_frame = frame.copy()
                        cv2.putText(display_frame, f"Invalid response: {response[:50]}",
                                    (10, 30), self.font, 0.5, (0, 0, 255), 2)

                    # Show frame
                    cv2.imshow(self.window_name, display_frame)

                    self.frame_count += 1

                    # Check for quit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False

        except websockets.exceptions.ConnectionClosed as e:
            print(f"Connection closed: {e}")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self._print_stats()

    def _draw_results(self, frame: np.ndarray, data: dict) -> np.ndarray:
        """Draw concentration results on frame"""
        display = frame.copy()
        h, w = display.shape[:2]

        # Check for error
        if "error" in data:
            cv2.putText(display, f"Error: {data['error']}", (10, 30),
                        self.font, 0.7, (0, 0, 255), 2)
            return display

        # Get response data
        is_concentrated = data.get("is_concentrated", False)
        status = data.get("status", "away")

        # Get color and label for status
        color = STATUS_COLORS.get(status, (128, 128, 128))
        label = STATUS_LABELS.get(status, status.upper())

        # Draw status panel
        panel_height = 120
        cv2.rectangle(display, (5, 5), (300, panel_height), (0, 0, 0), -1)
        cv2.rectangle(display, (5, 5), (300, panel_height), color, 3)

        # Title
        cv2.putText(display, "Concentration Monitor", (15, 30),
                    self.font, 0.6, (255, 255, 255), 1)

        # Status (large)
        cv2.putText(display, label, (15, 70),
                    self.font, 1.2, color, 3)

        # Concentrated indicator
        indicator = "YES" if is_concentrated else "NO"
        indicator_color = (0, 255, 0) if is_concentrated else (0, 0, 255)
        cv2.putText(display, f"Concentrated: {indicator}", (15, 100),
                    self.font, 0.5, indicator_color, 1)

        # FPS (bottom right of panel)
        if self.start_time and self.frame_count > 0:
            elapsed = time.time() - self.start_time
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(display, f"FPS: {fps:.1f}", (220, 100),
                        self.font, 0.4, (150, 150, 150), 1)

        # Frame count (top right)
        cv2.putText(display, f"Frame: {self.frame_count}", (w - 120, 25),
                    self.font, 0.4, (150, 150, 150), 1)

        # Draw status indicator bar at bottom
        bar_height = 30
        cv2.rectangle(display, (0, h - bar_height), (w, h), color, -1)
        cv2.putText(display, f"Status: {label}", (10, h - 8),
                    self.font, 0.6, (255, 255, 255), 2)

        return display

    def _print_stats(self):
        """Print session statistics"""
        if self.start_time:
            elapsed = time.time() - self.start_time
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            print(f"\n--- Session Stats ---")
            print(f"Total frames: {self.frame_count}")
            print(f"Duration: {elapsed:.1f}s")
            print(f"Average FPS: {fps:.1f}")


async def main():
    parser = argparse.ArgumentParser(description="Concentration Detection WebSocket Test Client")
    parser.add_argument("--url", default="ws://localhost:8000/ws/concentrate",
                        help="WebSocket server URL")
    args = parser.parse_args()

    client = ConcentrationTestClient(url=args.url)
    await client.run()


if __name__ == "__main__":
    asyncio.run(main())