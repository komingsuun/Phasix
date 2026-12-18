"""Class untuk mengelola kernel module v4l2loopback."""

import os
import subprocess
import time
from typing import Sequence

from .config import (
    MODPROBE_LOAD_CMD,
    MODPROBE_REMOVE_CMD,
    INPUT_DEVICE,
    OUTPUT_DEVICE,
)
from .exceptions import (
    ModprobeLoadError,
    ModprobeRemoveError,
    DeviceMissingError,
    OutputDeviceMissingError,
)


class V4l2Loopback:
    """
    Mengelola lifecycle modul v4l2loopback.

    Contoh:
        loop = V4l2Loopback()
        loop.setup()      # remove + load + verifikasi device
        ...
        loop.teardown()   # remove saat selesai
    """

    def __init__(
        self,
        remove_cmd: Sequence[str] = MODPROBE_REMOVE_CMD,
        load_cmd: Sequence[str] = MODPROBE_LOAD_CMD,
        input_device: str = INPUT_DEVICE,
        output_device: str = OUTPUT_DEVICE,
        logger=print,
    ):
        self.remove_cmd = list(remove_cmd)
        self.load_cmd = list(load_cmd)
        self.input_device = input_device
        self.output_device = output_device
        self.log = logger

    # ---------- public API ----------
    def setup(self) -> None:
        """Full setup: remove lama → load baru → verifikasi device."""
        self.remove()
        self.load()
        self.verify_devices()

    def remove(self) -> None:
        """Hapus modul. Tidak fatal jika modul memang belum ada."""
        self.log("Menghapus modul v4l2loopback lama...")
        try:
            r = subprocess.run(
                self.remove_cmd,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as e:
            raise ModprobeRemoveError(f"modprobe tidak ditemukan: {e}") from e

        # Non-zero di sini OK (modul belum ter-load)
        if r.returncode != 0 and r.stderr:
            self.log(f"Info: modprobe -r mengembalikan {r.returncode}: {r.stderr.strip()}")

    def load(self) -> None:
        """Load modul dengan parameter. Fatal jika gagal."""
        self.log("Memuat modul v4l2loopback...")
        try:
            r = subprocess.run(
                self.load_cmd,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as e:
            raise ModprobeLoadError(f"modprobe tidak ditemukan: {e}") from e

        if r.returncode != 0:
            raise ModprobeLoadError(
                f"modprobe load gagal (exit {r.returncode}): {r.stderr.strip()}"
            )

    def verify_devices(self, timeout: float = 3.0) -> None:
        """Pastikan input & output device tersedia."""
        if not os.path.exists(self.input_device):
            raise DeviceMissingError(f"{self.input_device} tidak ditemukan")

        if not self._wait_for(self.output_device, timeout):
            raise OutputDeviceMissingError(
                f"{self.output_device} tidak muncul setelah modprobe"
            )

    def teardown(self) -> None:
        """Cleanup: hapus modul. Aman dipanggil berulang."""
        self.log("Cleanup: menghapus modul v4l2loopback...")
        subprocess.run(self.remove_cmd, capture_output=True, text=True)

    # ---------- internal ----------
    @staticmethod
    def _wait_for(path: str, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if os.path.exists(path):
                return True
            time.sleep(0.1)
        return os.path.exists(path)