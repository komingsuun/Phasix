from time import time

import cv2
import numpy as np

from config import CONFIG
from core.background import BackgroundManager
from core.camera import CameraInput, CameraOutput
from core.control import PipeController
from core.gpu_processor import CloakProcessor
from core.overlay import apply_logo


class PhasixPipeline:
    def __init__(self, config=CONFIG):
        self.config = config
        self.input_camera = None
        self.output_camera = None
        self.controller = None
        self.processor = None
        self.background = None
        self.running = False

    def initialize(self):
        print("🎯 PHASIX - VIRTUAL CAMERA MODE")
        print("========================================")

        print(f"📹 Opening input camera: {self.config.input_device}")
        self.input_camera = CameraInput(
            self.config.input_device,
            self.config.model_imgsz,
            self.config.model_imgsz,
        )

        width = self.input_camera.width
        height = self.input_camera.height
        print(f"📐 Actual frame size: {width}x{height}")

        # Model dan buffer GPU dibuat setelah resolusi kamera diketahui.
        self.processor = CloakProcessor(
            self.config, width=width, height=height
        )

        print(f"📤 Opening output camera: {self.config.output_device}")
        self.output_camera = CameraOutput(
            self.config.output_device,
            width,
            height,
            self.config.default_fps,
        )

        self.background = BackgroundManager(
            self.config, self.processor
        )
        self.background.load()

        self.controller = PipeController(self.config.pipe_path)
        self.controller.start()

        print("----------------------------------------")
        print(f"Input : {self.config.input_device}")
        print(f"Output: {self.config.output_device}")
        print(f"Size  : {width}x{height}")
        print("Controls:")
        print(f"  echo s > {self.config.pipe_path}  # capture background")
        print(f"  echo q > {self.config.pipe_path}  # quit")
        print("🚀 Phasix running!")

    def _handle_commands(self, current_frame):
        for command in self.controller.get_commands():
            if command == "s":
                print("📸 Capture background image from active video...")
                self.background.capture(current_frame)
            elif command == "q":
                print("🛑 Quit signal")
                self.running = False

    def run(self):
        try:
            self.initialize()
            self.running = True
            frame_count = 0
            frame_times = []

            while self.running:
                start_time = time()
                ret, frame = self.input_camera.read()

                if not ret:
                    frame = np.zeros(
                        (
                            self.input_camera.height,
                            self.input_camera.width,
                            3,
                        ),
                        dtype=np.uint8,
                    )

                # Frame mentah dipakai untuk capture background.
                self._handle_commands(frame.copy())

                processed_frame, person_count = self.processor.process(frame)
                processed_frame = apply_logo(processed_frame, self.config)

                # Mirror output, mengikuti perilaku main.py sebelumnya.
                processed_frame = cv2.flip(processed_frame, 1)
                self.output_camera.send(processed_frame)

                frame_times.append(time() - start_time)
                if len(frame_times) > 30:
                    frame_times.pop(0)

                elapsed = sum(frame_times)
                fps = len(frame_times) / elapsed if elapsed > 0 else 0

                if frame_count % 30 == 0:
                    print(
                        f"🎥 Frame {frame_count} | FPS: {fps:.1f} "
                        f"| Persons: {person_count} "
                        f"| BG: {self.background.status} "
                        f"| imgsz: {self.config.model_imgsz}"
                    )

                frame_count += 1

        except KeyboardInterrupt:
            print("\\n🛑 Interrupted")
        finally:
            self.close()

    def close(self):
        print("Cleaning up...")
        self.running = False

        if self.controller is not None:
            self.controller.stop()
        if self.input_camera is not None:
            self.input_camera.release()
        if self.output_camera is not None:
            self.output_camera.close()

        cv2.destroyAllWindows()
        print("✅ Done!")
