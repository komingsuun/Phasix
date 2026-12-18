class AutomasiError(Exception):
    """Base error dengan exit code."""
    exit_code: int = 99

    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class ModprobeRemoveError(AutomasiError):
    exit_code = 10


class ModprobeLoadError(AutomasiError):
    exit_code = 11


class DeviceMissingError(AutomasiError):
    exit_code = 12


class OutputDeviceMissingError(DeviceMissingError):
    exit_code = 13


class FFmpegStartError(AutomasiError):
    exit_code = 14


class FFmpegRuntimeError(AutomasiError):
    exit_code = 15


class ToolMissingError(AutomasiError):
    exit_code = 16