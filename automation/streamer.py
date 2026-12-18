"""Class wrapper untuk ffmpeg streaming ke v4l2loopback."""

import signal
import subprocess
import sys
from typing import Sequence

from .config import FFMPEG_CMD
from .exceptions import FFmpegStartError, FFmpegRuntimeError


class FFmpegStreamer:
    """
    Menjalankan ffmpeg sebagai subprocess dan streaming stderr ke log.

    Contoh:
        with FFmpegStreamer() as s:
            s.run()
    """

    def __init__(self, cmd: Sequence[str] = FFMPEG_CMD, logger=print):
        self.cmd = list(cmd)
        self.log = logger
        self._proc: subprocess.Popen | None = None

    # ---------- public API ----------
    def start(self) -> None:
        """Jalankan ffmpeg (non-blocking)."""
        self.log(f"Menjalankan ffmpeg: {' '.join(self.cmd)}")
        try:
            self._proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception as e:
            raise FFmpegStartError(f"gagal menjalankan ffmpeg: {e}") from e

    def run(self) -> int:
        """Jalankan ffmpeg dan tunggu sampai selesai (blocking)."""
        self.start()
        return self.wait()

    def wait(self) -> int:
        assert self._proc is not None, "ffmpeg belum di-start"

        # Forward stderr ffmpeg ke stderr kita
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            sys.stderr.write(f"[ffmpeg] {line}")
            sys.stderr.flush()

        rc = self._proc.wait()
        self._proc = None
        if rc != 0:
            raise FFmpegRuntimeError(f"ffmpeg keluar dengan status {rc}")
        return rc

    def stop(self, timeout: float = 5.0) -> None:
        """Hentikan ffmpeg dengan sopan, lalu paksa bila perlu."""
        if self._proc is None:
            return
        self.log("Menghentikan ffmpeg...")
        self._proc.terminate()
        try:
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None

    # ---------- context manager ----------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False