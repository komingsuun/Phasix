"""Konfigurasi & exit code terpusat."""

# ==== Exit codes ====
EXIT_OK              = 0
EXIT_MODPROBE_REMOVE = 10
EXIT_MODPROBE_LOAD   = 11
EXIT_INPUT_MISSING   = 12
EXIT_OUTPUT_MISSING  = 13
EXIT_FFMPEG_START    = 14
EXIT_FFMPEG_RUNTIME  = 15
EXIT_TOOL_MISSING    = 16
EXIT_UNEXPECTED      = 99

# ==== Perangkat ====
INPUT_DEVICE  = "/dev/video0"
OUTPUT_DEVICE = "/dev/video10"

# ==== Perintah modprobe ====
MODPROBE_REMOVE_CMD = ["sudo", "modprobe", "-r", "v4l2loopback"]
MODPROBE_LOAD_CMD = [
    "sudo", "modprobe", "v4l2loopback",
    "nr_devices=3",
    "exclusive_caps=1,1,1",
    "video_nr=10,11,12",
    "card_label=v4l2cam10,v4l2cam11,v4l2cam12",
]

# ==== Perintah ffmpeg ====
FFMPEG_CMD = [
    "ffmpeg",
    "-f", "v4l2",
    "-input_format", "mjpeg",
    "-framerate", "30",
    "-video_size", "1280x720",
    "-i", INPUT_DEVICE,
    "-vf", "format=yuyv422",
    "-f", "v4l2",
    "-r", "30",
    OUTPUT_DEVICE,
]

# ==== Tools wajib ====
REQUIRED_TOOLS = ("sudo", "modprobe", "ffmpeg")