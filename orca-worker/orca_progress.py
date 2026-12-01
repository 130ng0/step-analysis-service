"""Forward Orca's Linux CLI progress without affecting the slice result."""

import json
import logging
import os
import select
import subprocess
from threading import Event, Thread

logger = logging.getLogger(__name__)


def _read_progress(fd, stopped, on_progress):
    remaining = b""
    latest = 0
    while True:
        ready, _, _ = select.select([fd], [], [], 0.1)
        if not ready:
            if stopped.is_set():
                return
            continue
        data = os.read(fd, 65536)
        remaining += data
        lines = remaining.split(b"\n")
        remaining = lines.pop()
        for line in lines:
            try:
                percent = int(json.loads(line)["total_percent"])
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
            if latest < percent <= 100:
                latest = percent
                on_progress(percent)


def run_orca(cmd, pipe_path, on_progress=None):
    working_directory = pipe_path.parent
    if on_progress is None or not hasattr(os, "mkfifo"):
        return subprocess.run(cmd, cwd=working_directory, capture_output=True, text=True)

    try:
        os.mkfifo(pipe_path, 0o600)
        fd = os.open(pipe_path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        logger.warning("Could not open Orca progress pipe", exc_info=True)
        return subprocess.run(cmd, cwd=working_directory, capture_output=True, text=True)

    stopped = Event()

    def read():
        try:
            _read_progress(fd, stopped, on_progress)
        except Exception:
            logger.warning("Could not read Orca progress pipe", exc_info=True)

    reader = Thread(target=read, daemon=True)
    try:
        reader.start()
        return subprocess.run(
            [cmd[0], "--pipe", str(pipe_path), *cmd[1:]],
            cwd=working_directory,
            capture_output=True,
            text=True,
        )
    finally:
        stopped.set()
        if reader.ident is not None:
            reader.join()
        os.close(fd)
