import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

try:
    from torchvision.transforms.functional import gaussian_blur as tv_gaussian_blur
    HAS_TV = True
except Exception:
    tv_gaussian_blur = None
    HAS_TV = False


class CloakProcessor:
    def __init__(self, config, width: int, height: int):
        self.config = config
        self.device = config.device
        self.width = width
        self.height = height

        print(f"🖥️ Torch device: {self.device}")
        print(f"📥 Loading {config.model_path} ...")
        self.model = YOLO(config.model_path)
        print("✅ Model siap!")

        # Buffer GPU dialokasikan sekali, bukan setiap frame.
        self.frame_gpu = torch.empty(
            (3, height, width), dtype=torch.float32, device=self.device
        )
        self.background_gpu = torch.zeros(
            (3, height, width), dtype=torch.float32, device=self.device
        )

    def _bgr_to_tensor(self, image, out=None):
        tensor = torch.from_numpy(image).to(self.device, non_blocking=True)
        tensor = tensor.permute(2, 0, 1).float().div_(255.0)

        if out is not None and out.shape == tensor.shape:
            out.copy_(tensor)
            return out
        return tensor

    @staticmethod
    def _tensor_to_bgr(tensor):
        tensor = tensor.clamp(0, 1).mul(255).byte()
        tensor = tensor.permute(1, 2, 0).contiguous()
        return tensor.cpu().numpy()

    def update_background(self, background):
        if background is None:
            background = np.zeros(
                (self.height, self.width, 3), dtype=np.uint8
            )

        if background.shape[:2] != (self.height, self.width):
            background = cv2.resize(
                background,
                (self.width, self.height),
                interpolation=cv2.INTER_LINEAR,
            )

        self.background_gpu.copy_(self._bgr_to_tensor(background))

    def _gaussian_blur_manual(self, image, kernel_size, sigma):
        image = image[None, None]
        axis = (
            torch.arange(kernel_size, device=image.device, dtype=image.dtype)
            - (kernel_size - 1) / 2.0
        )
        kernel = torch.exp(-(axis ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()

        horizontal = kernel.view(1, 1, 1, kernel_size)
        vertical = kernel.view(1, 1, kernel_size, 1)

        image = F.conv2d(
            image, horizontal, padding=(0, kernel_size // 2)
        )
        image = F.conv2d(
            image, vertical, padding=(kernel_size // 2, 0)
        )
        return image[0, 0]

    def _extract_person_masks(self, frame):
        results = self.model(
            frame,
            imgsz=self.config.model_imgsz,
            quantize=32,
            conf=self.config.confidence,
            iou=self.config.iou,
            verbose=False,
        )

        person_count = 0
        masks = []

        if results and len(results) > 0:
            result = results[0]
            if result.masks is not None and result.boxes is not None:
                classes = result.boxes.cls
                for index in range(len(classes)):
                    if int(classes[index].item()) == 0:
                        person_count += 1
                        masks.append(result.masks.data[index])

        return masks, person_count

    def _apply_cloak(self, frame, masks):
        height, width = frame.shape[:2]
        frame_gpu = self._bgr_to_tensor(frame, out=self.frame_gpu)

        if not masks:
            return self._tensor_to_bgr(frame_gpu)

        combined = None
        for mask in masks:
            if mask.dtype != torch.float32:
                mask = mask.float()

            resized = F.interpolate(
                mask[None, None],
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            binary = (resized > self.config.mask_threshold).float()
            combined = (
                binary if combined is None
                else torch.maximum(combined, binary)
            )

        kernel = self.config.dilate_kernel
        for _ in range(self.config.dilate_iter):
            combined = F.max_pool2d(
                combined[None, None],
                kernel_size=kernel,
                stride=1,
                padding=kernel // 2,
            )[0, 0]

        radius = self.config.feather_radius
        if radius > 0:
            kernel_size = radius * 2 + 1
            if HAS_TV:
                combined = tv_gaussian_blur(
                    combined[None],
                    [kernel_size, kernel_size],
                    sigma=radius,
                )[0]
            else:
                combined = self._gaussian_blur_manual(
                    combined, kernel_size, radius
                )

        alpha = combined.unsqueeze(0)
        output = (
            alpha * self.background_gpu
            + (1.0 - alpha) * frame_gpu
        )
        return self._tensor_to_bgr(output)

    def process(self, frame):
        masks, person_count = self._extract_person_masks(frame)
        return self._apply_cloak(frame, masks), person_count
