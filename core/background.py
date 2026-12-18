import cv2


class BackgroundManager:
    def __init__(self, config, processor):
        self.config = config
        self.processor = processor
        self.status = "default black"

    def load(self):
        background = cv2.imread(self.config.background_path)
        if background is None:
            self.processor.update_background(None)
            self.status = "Hitam (default)"
            print("⚠️ Background tidak ditemukan, pakai hitam")
            return

        self.processor.update_background(background)
        self.status = self.config.background_path
        print("✅ Background loaded")

    def capture(self, frame):
        if frame is None:
            print("⚠️ Belum ada frame untuk capture")
            return

        try:
            if not cv2.imwrite(self.config.background_path, frame):
                raise RuntimeError("cv2.imwrite returned False")

            self.processor.update_background(frame.copy())
            self.status = "from video"
            print(
                f"✅ Background captured! "
                f"({frame.shape[1]}x{frame.shape[0]})"
            )
        except Exception as error:
            print(f"❌ Gagal capture background: {error}")
