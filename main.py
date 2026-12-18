import os
import sys
import threading
from time import time

import cv2
import numpy as np
import pyvirtualcam
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from core import worker

# torchvision optional, fallback ke konvolusi manual kalau tidak ada
try:
    from torchvision.transforms.functional import gaussian_blur as tv_gaussian_blur
    HAS_TV = True
except Exception:
    HAS_TV = False

# ============================================
# KONFIGURASI
# ============================================
INPUT_DEVICE = '/dev/video10'
OUTPUT_DEVICE = '/dev/video11'
MODEL_IMGSZ = 512
TARGET_WIDTH = MODEL_IMGSZ
TARGET_HEIGHT = MODEL_IMGSZ
PIPE_PATH = '/tmp/yolo_control'
DEFAULT_FPS = 30

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🖥️  Torch device: {DEVICE}")

# ============================================
# GLOBAL STATE
# ============================================
running = True
last_frame_for_capture = None   # frame mentah (belum di-mirror) untuk capture background
back_ground = None              # np.ndarray BGR
bg_status = "default black"

scoreboard_text = "Phasix"
scoreboard_position = "top-right"
scoreboard_bg_alpha = 0.5

# Parameter cloak
FEATHER_RADIUS = 3        # harus ganjil saat dipakai di Gaussian (2*r+1)
DILATE_ITER = 3
DILATE_KERNEL = 5
MASK_THRESHOLD = 0.5

# ============================================
# LOAD MODEL
# ============================================
MODEL_PATH = "./models/yolo26n-seg.pt"
print(f"📥 Loading {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
print("✅ Model siap!")

# ============================================
# BUKA INPUT CAMERA
# ============================================
print(f"📹 Opening virtual camera input: {INPUT_DEVICE}")
cap = cv2.VideoCapture(INPUT_DEVICE)
if not cap.isOpened():
    print(f"❌ Cannot open {INPUT_DEVICE}")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)

ret, test_frame = cap.read()
if ret:
    actual_h, actual_w = test_frame.shape[:2]
    print(f"📐 Actual frame size: {actual_w}x{actual_h}")
    TARGET_WIDTH, TARGET_HEIGHT = actual_w, actual_h
else:
    print("⚠️ Cannot read test frame, pakai default size")

print(f"✅ Input opened: {INPUT_DEVICE} ({TARGET_WIDTH}x{TARGET_HEIGHT})")

# ============================================
# BUKA OUTPUT VIRTUAL CAMERA
# ============================================
print(f"📤 Opening virtual camera output: {OUTPUT_DEVICE}")
try:
    virtual_output = pyvirtualcam.Camera(
        width=TARGET_WIDTH,
        height=TARGET_HEIGHT,
        fps=DEFAULT_FPS,
        device=OUTPUT_DEVICE,
        backend='v4l2loopback'
    )
    print(f"✅ Virtual output ready: {OUTPUT_DEVICE}")
except Exception as e:
    print(f"❌ Cannot open {OUTPUT_DEVICE}: {e}")
    cap.release()
    sys.exit(1)

# ============================================
# PRE-ALLOCATE TENSOR GPU (di luar loop)
# ============================================
# Kernel dilasi sebagai max_pool2d (efektif = dilate kotak)
# max_pool2d dengan kernel K, stride 1, padding K//2 == dilate dengan kernel KxK
DILATE_PAD = DILATE_KERNEL // 2

# Preallocate buffer untuk frame (channel-first float 0..1)
frame_gpu = torch.empty((3, TARGET_HEIGHT, TARGET_WIDTH), dtype=torch.float32, device=DEVICE)

# Background tensor (akan di-update saat capture)
bg_gpu = torch.zeros((3, TARGET_HEIGHT, TARGET_WIDTH), dtype=torch.float32, device=DEVICE)


def np_bgr_to_gpu_tensor(img_bgr, out=None):
    """Konversi np BGR uint8 (H,W,3) → tensor (3,H,W) float32 0..1 di GPU."""
    t = torch.from_numpy(img_bgr).to(DEVICE, non_blocking=True)
    t = t.permute(2, 0, 1).float().div_(255.0)
    if out is not None and out.shape == t.shape:
        out.copy_(t)
        return out
    return t


def gpu_tensor_to_np_bgr(t):
    """tensor (3,H,W) float 0..1 → np BGR uint8."""
    t = t.clamp_(0, 1).mul_(255).byte().permute(1, 2, 0).contiguous()
    return t.cpu().numpy()


def update_background_gpu(bg_np):
    """Resize background ke TARGET dan upload ke bg_gpu."""
    global back_ground
    if bg_np is None:
        bg_np = np.zeros((TARGET_HEIGHT, TARGET_WIDTH, 3), dtype=np.uint8)
    if bg_np.shape[1] != TARGET_WIDTH or bg_np.shape[0] != TARGET_HEIGHT:
        bg_np = cv2.resize(bg_np, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)
    back_ground = bg_np
    bg_gpu.copy_(np_bgr_to_gpu_tensor(bg_np))


# ============================================
# FUNGSI CLoak (GPU)
# ============================================
def apply_cloak_gpu(frame_np_bgr, masks_list, bg_tensor):
    """
    frame_np_bgr : np.ndarray (H,W,3) uint8 BGR  (akan di-upload sekali)
    masks_list   : list torch.Tensor (H',W') di GPU (output dari YOLO, belum di-resize)
    bg_tensor    : tensor (3,H,W) float 0..1 di GPU

    Return       : np.ndarray (H,W,3) uint8 BGR hasil cloak (atau frame asli kalau tidak ada mask)
    """
    H, W = frame_np_bgr.shape[:2]

    # 1. Upload frame ke GPU (1 upload per frame)
    frame_gpu_local = np_bgr_to_gpu_tensor(frame_np_bgr, out=frame_gpu)

    if not masks_list:
        # Tidak ada orang → langsung download
        return gpu_tensor_to_np_bgr(frame_gpu_local)

    # 2. Resize semua mask ke (H,W) di GPU + threshold + combine (max)
    combined = None
    for m in masks_list:
        # pastikan float32 (YOLO kadang keluar uint8)
        if m.dtype != torch.float32:
            m = m.float()
        m_up = F.interpolate(
            m[None, None], size=(H, W), mode='bilinear', align_corners=False
        )[0, 0]
        m_bin = (m_up > MASK_THRESHOLD).float()
        combined = m_bin if combined is None else torch.maximum(combined, m_bin)

    # 3. Dilasi via max_pool2d (efektif dilate kotak)
    for _ in range(DILATE_ITER):
        combined = F.max_pool2d(
            combined[None, None], kernel_size=DILATE_KERNEL,
            stride=1, padding=DILATE_PAD
        )[0, 0]

    # 4. Feather blur (Gaussian) di GPU
    k = FEATHER_RADIUS * 2 + 1
    if HAS_TV:
        # tv_gaussian_blur butuh (..., H, W)
        combined = tv_gaussian_blur(combined[None], [k, k], sigma=FEATHER_RADIUS)[0]
    else:
        # Fallback: separable Gaussian via conv2d
        combined = _gaussian_blur_manual(combined, k, FEATHER_RADIUS)

    # 5. Alpha blend di GPU: alpha*bg + (1-alpha)*frame
    alpha = combined.unsqueeze(0)                     # (1,H,W)
    cloaked = alpha * bg_tensor + (1.0 - alpha) * frame_gpu_local

    # 6. Download hasil (1 download per frame)
    return gpu_tensor_to_np_bgr(cloaked)


def _gaussian_blur_manual(x, ksize, sigma):
    """Fallback Gaussian blur (separable) via conv2d kalau torchvision tidak ada."""
    x = x[None, None]  # (1,1,H,W)
    # 1D kernel
    ax = torch.arange(ksize, device=x.device, dtype=x.dtype) - (ksize - 1) / 2.0
    kernel1d = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    kernel1d = kernel1d / kernel1d.sum()
    # horizontal
    kh = kernel1d.view(1, 1, 1, ksize).repeat(1, 1, 1, 1)
    x = F.conv2d(x, kh, padding=(0, ksize // 2))
    # vertical
    kv = kernel1d.view(1, 1, ksize, 1).repeat(1, 1, 1, 1)
    x = F.conv2d(x, kv, padding=(ksize // 2, 0))
    return x[0, 0]


# ============================================
# FUNGSI SCOREBOARD (CPU, tetap)
# ============================================
def draw_scoreboard(frame, text, position="top-right", bg_alpha=0.5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2
    text_color = (255, 255, 255)
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    padding = 10
    margin = 70

    if position == "top-right":
        x = frame.shape[1] - text_width - padding - margin
        y = padding + margin + text_height
    elif position == "top-left":
        x = padding + margin
        y = padding + margin + text_height
    elif position == "bottom-right":
        x = frame.shape[1] - text_width - padding - margin
        y = frame.shape[0] - padding - margin
    else:
        x = padding + margin
        y = frame.shape[0] - padding - margin

    rect_x1, rect_y1 = x - padding, y - text_height - padding
    rect_x2, rect_y2 = x + text_width + padding, y + padding

    overlay = frame.copy()
    cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0)
    cv2.putText(out, text, (x, y), font, font_scale, text_color, font_thickness, cv2.LINE_AA)
    return out


# ============================================
# CAPTURE BACKGROUND
# ============================================
def capture_current_frame_as_background(frame):
    try:
        cv2.imwrite("background.png", frame)
        print(f"✅ Background captured! ({frame.shape[1]}x{frame.shape[0]})")
        return frame.copy(), True
    except Exception as e:
        print(f"❌ Gagal capture background: {e}")
        return None, False


# ============================================
# INISIALISASI BACKGROUND
# ============================================
print("\n🎯 YOLOv8 SEGMENTATION - VIRTUAL CAMERA MODE (GPU pipeline)")
print("=========================================================")
print(f"Input:  {INPUT_DEVICE}")
print(f"Output: {OUTPUT_DEVICE}")
print(f"Size:   {TARGET_WIDTH}x{TARGET_HEIGHT}")
print(f"Model imgsz: {MODEL_IMGSZ}")
print("=========================================================")
print("🎮 KONTROL:")
print("   echo s > /tmp/yolo_control  → Ambil background")
print("   echo q > /tmp/yolo_control  → Keluar program")
print("=========================================================\n")

temp_bg = cv2.imread("background.png")
if temp_bg is None:
    update_background_gpu(None)
    bg_status = "Hitam (default)"
    print("⚠️ Background tidak ditemukan, pakai hitam")
else:
    update_background_gpu(temp_bg)
    bg_status = "background.png"
    print(f"✅ Background loaded: {TARGET_WIDTH}x{TARGET_HEIGHT}")

# ============================================
# NAMED PIPE
# ============================================
if os.path.exists(PIPE_PATH):
    os.unlink(PIPE_PATH)
os.mkfifo(PIPE_PATH)
print(f"✅ Named pipe: {PIPE_PATH}\n")


def pipe_listener():
    global running, last_frame_for_capture, bg_status
    while running:
        try:
            with open(PIPE_PATH, 'r') as pipe:
                command = pipe.read().strip().lower()

            if command == 's':
                print("\n📸 Mengambil background dari video...")
                if last_frame_for_capture is not None:
                    new_bg, ok = capture_current_frame_as_background(last_frame_for_capture)
                    if ok:
                        update_background_gpu(new_bg)
                        bg_status = "from video"
                        print("✅ Background diupdate!")
                else:
                    print("⚠️ Belum ada frame")
            elif command == 'q':
                print("\n🛑 Quit signal")
                running = False
                break
        except Exception as e:
            if running:
                print(f"⚠️ Pipe error: {e}")


pipe_thread = threading.Thread(target=pipe_listener, daemon=True)
pipe_thread.start()

# ============================================
# MAIN LOOP
# ============================================
fps_counter = []
frame_count = 0

print("🚀 Program running!\n")

try:
    while running:
        start_time = time()

        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((TARGET_HEIGHT, TARGET_WIDTH, 3), dtype=np.uint8)

        # Simpan frame mentah (belum mirror) untuk capture background
        last_frame_for_capture = frame.copy()

        # YOLO inference (GPU otomatis kalau tersedia)
        results = model(frame, imgsz=MODEL_IMGSZ, half=False, conf=0.3, iou=0.5, verbose=False)

        person_count = 0
        masks_list = []

        if results and len(results) > 0:
            result = results[0]
            if result.masks is not None:
                cls = result.boxes.cls
                masks = result.masks.data
                for i in range(len(cls)):
                    if int(cls[i].item()) == 0:  # person
                        person_count += 1
                        masks_list.append(masks[i])   # tetap di GPU, tidak .cpu()

        # Pipeline cloak di GPU
        processed_frame = apply_cloak_gpu(frame, masks_list, bg_gpu)

        # Scoreboard tetap di CPU
        # processed_frame = draw_scoreboard(
        #     processed_frame, scoreboard_text, scoreboard_position, scoreboard_bg_alpha
        # )

        processed_frame = worker.burn_in_logo(
            processed_frame,
            "assets/logo_square.png",
            width_ratio=0.15,
            position="top-left",
            margin=28,
            opacity=0.5,

        )

        # Mirror output (kalau memang perlu). Kalau OBS sudah mirror, bisa dihapus.
        processed_frame = cv2.flip(processed_frame, 1)

        # Kirim ke virtual camera
        frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        virtual_output.send(frame_rgb)
        virtual_output.sleep_until_next_frame()

        # FPS
        frame_time = time() - start_time
        fps_counter.append(frame_time)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        fps = len(fps_counter) / sum(fps_counter) if sum(fps_counter) > 0 else 0

        if frame_count % 30 == 0:
            print(f"🎥 Frame {frame_count} | FPS: {fps:.1f} | Persons: {person_count} | BG: {bg_status} | imgsz: {MODEL_IMGSZ}")

        frame_count += 1

except KeyboardInterrupt:
    print("\n🛑 Interrupted")

finally:
    print("Cleaning up...")
    running = False
    cap.release()
    virtual_output.close()
    if os.path.exists(PIPE_PATH):
        os.unlink(PIPE_PATH)
    cv2.destroyAllWindows()
    print("✅ Done!")
