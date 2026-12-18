import os
import queue
import threading


class PipeController:
    """Menerima perintah dari FIFO dan meneruskannya ke main loop."""

    def __init__(self, pipe_path):
        self.pipe_path = pipe_path
        self.commands = queue.Queue()
        self.running = threading.Event()
        self.thread = None

    def start(self):
        if os.path.exists(self.pipe_path):
            os.unlink(self.pipe_path)
        os.mkfifo(self.pipe_path)

        self.running.set()
        self.thread = threading.Thread(
            target=self._listen, daemon=True
        )
        self.thread.start()
        print(f"✅ Named pipe: {self.pipe_path}")

    def _listen(self):
        while self.running.is_set():
            try:
                with open(self.pipe_path, "r") as pipe:
                    command = pipe.read().strip().lower()

                if command in ("s", "q"):
                    self.commands.put(command)
                    if command == "q":
                        break
            except (OSError, EOFError) as error:
                if self.running.is_set():
                    print(f"⚠️ Pipe error: {error}")

    def get_commands(self):
        items = []
        while True:
            try:
                items.append(self.commands.get_nowait())
            except queue.Empty:
                break
        return items

    def stop(self):
        self.running.clear()
        if os.path.exists(self.pipe_path):
            os.unlink(self.pipe_path)
