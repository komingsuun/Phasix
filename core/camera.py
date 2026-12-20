import sys

import cv2
import pyvirtualcam


class CameraInput:
    def __init__(self, device: str, width: int, height: int):
        self.device = device
        self.capture = cv2.VideoCapture(device, cv2.CAP_FFMPEG)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)

        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open input camera: {device}")

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # Probe frame untuk mengetahui resolusi aktual.
        ret, frame = self.capture.read()
        if not ret:
            self.capture.release()
            raise RuntimeError(f"Cannot read test frame from: {device}")

        self.height, self.width = frame.shape[:2]
        self.first_frame = frame

    def read(self):
        return self.capture.read()

    def release(self):
        if self.capture is not None:
            self.capture.release()


class CameraOutput:
    def __init__(self, device: str, width: int, height: int, fps: int):
        self.camera = pyvirtualcam.Camera(
            width=width,
            height=height,
            fps=fps,
            device=device,
            backend="v4l2loopback",
        )

    def send(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.camera.send(frame_rgb)
        self.camera.sleep_until_next_frame()

    def close(self):
        if self.camera is not None:
            self.camera.close()
