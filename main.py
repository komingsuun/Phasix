from typing import Optional, Tuple
import cv2
import numpy as np
import time


class Config:
    """Konfigurasi"""
    INPUT_DEVICE = '/dev/video10'
    OUTPUT_DEVICE = '/dev/video11'

     # Frame
    TARGET_WIDTH = 640
    TARGET_HEIGHT = 480

class CameraReader:
    """Membaca frame dari virtual camera input"""

    def __init__(self, device: str, width: int, height: int):
        self.device = device
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
        self.actual_width = width
        self.actual_height = height

    def open(self) -> bool:
        """Buka koneksi ke camera"""
        self.cap = cv2.VideoCapture(self.device)
        if not self.cap.isOpened():
            print(f"❌ Cannot open {self.device}")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        # Cek ukuran aktual
        ret, test_frame = self.cap.read()
        if ret:
            actual_h, actual_w = test_frame.shape[:2]
            self.actual_width = actual_w
            self.actual_height = actual_h
            print(f"📐 Actual frame size: {actual_w}x{actual_h}")

            if actual_w != self.width or actual_h != self.height:
                print(f"⚠️ Using actual size: {actual_w}x{actual_h}")
        else:
            print("⚠️ Cannot read test frame")

        return True

    def read(self) -> np.ndarray:
        """Baca satu frame"""
        if self.cap is None:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        ret, frame = self.cap.read()
        if not ret:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        return frame

    def get_frame_size(self) -> Tuple[int, int]:
        """Dapatkan ukuran frame aktual"""
        return self.actual_width, self.actual_height

    def release(self):
        """Release camera"""
        if self.cap:
            self.cap.release()

def main1():
    config = Config()
    camera = CameraReader(
        config.INPUT_DEVICE,
        config.TARGET_WIDTH,
        config.TARGET_HEIGHT
    )
    if not camera.open():
        return False

    camera.release()
    return None

def main():
    config = Config()
    camera = CameraReader(
        config.INPUT_DEVICE,
        config.TARGET_WIDTH,
        config.TARGET_HEIGHT
    )
    if not camera.open():
        return False

    window_name = 'Camera Preview'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    actual_w, actual_h = camera.get_frame_size()
    cv2.resizeWindow(window_name, actual_w, actual_h)

    print("🔴 Tekan 'q' atau 'ESC' untuk keluar")
    print(f"📐 Display size: {actual_w}x{actual_h}")

    # Variabel untuk FPS
    fps = 0
    frame_count = 0
    start_time = time.time()

    while True:
        frame = camera.read()

        if frame is None or frame.size == 0:
            print("⚠️ Frame kosong, melanjutkan...")
            continue

        # Hitung FPS setiap 30 frame
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed_time = time.time() - start_time
            fps = 30 / elapsed_time if elapsed_time > 0 else 0
            start_time = time.time()
            frame_count = 0

        # Tampilkan FPS di frame (optional)
        cv2.putText(
            frame,
            f'FPS: {fps:.1f}',
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Tampilkan ukuran frame (optional)
        h, w = frame.shape[:2]
        cv2.putText(
            frame,
            f'{w}x{h}',
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("👋 Keluar...")
            break

    cv2.destroyAllWindows()
    camera.release()
    print("✅ Selesai")
    return True

if __name__ == "__main__":
    main()
