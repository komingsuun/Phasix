from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Config:
    input_device: str = "/dev/video10"
    output_device: str = "/dev/video11"
    model_path: str = "./models/yolo26n-seg.pt"
    model_imgsz: int = 736
    default_fps: int = 30
    pipe_path: str = "/tmp/yolo_control"
    background_path: str = "background.png"
    logo_path: str = "assets/logo_square.png"

    # YOLO
    confidence: float = 0.3
    iou: float = 0.5

    # Cloak mask
    feather_radius: int = 3
    dilate_iter: int = 3
    dilate_kernel: int = 5
    mask_threshold: float = 0.5

    # Logo
    logo_width_ratio: float = 0.15
    logo_position: str = "top-right"
    logo_margin: int = 28
    logo_opacity: float = 0.8

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"


CONFIG = Config()
