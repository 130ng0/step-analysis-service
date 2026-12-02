from __future__ import annotations

import math
import struct
import time
from statistics import median

import numpy as np


def slice_profile_bucket(payload: dict, stl_bytes: bytes) -> str:
    material = payload.get("material_profile")
    nozzle = payload.get("nozzle_diameter_mm") or ("0.4" if material in {"pc_fr", "tpu"} else "0.6")
    support = payload.get("support_material_type") or "none"
    # Group model byte sizes in factors of eight. This approximates the mesh
    # complexity without reading the whole mesh again.
    size_bucket = max(1, len(stl_bytes)).bit_length() // 3
    layer_height = payload.get("layer_height_mm") or "default"
    return f"n200-adaptive-cubic:{nozzle}:{support}:{size_bucket}:{_height_bucket(stl_bytes)}:{layer_height}"


def _height_bucket(stl_bytes: bytes) -> str:
    if len(stl_bytes) < 134:
        return "unknown"
    triangle_count = struct.unpack_from("<I", stl_bytes, 80)[0]
    if len(stl_bytes) != 84 + 50 * triangle_count:
        return "unknown"  # ASCII STL or non-standard binary STL.

    # Binary STL stores three Z coordinates per 50-byte triangle record.
    # Read a strided view to estimate layer count without duplicating the mesh.
    z_values = np.ndarray(
        shape=(triangle_count, 3), dtype="<f4", buffer=stl_bytes, offset=104, strides=(50, 12),
    )
    height = float(z_values.max()) - float(z_values.min())
    return str(max(1, int(height)).bit_length() // 2) if math.isfinite(height) else "unknown"


class SliceTiming:
    def __init__(self, history: list[dict[str, float]], started: float):
        self.started = started
        self.history = history
        self.checkpoints: dict[str, float] = {}

    def reach(self, checkpoint: str) -> int | None:
        self.checkpoints.setdefault(checkpoint, time.monotonic())
        return self.estimate()

    def estimate(self, slice_percent: int = 0) -> int | None:
        now = time.monotonic()
        for checkpoint, reached_at in reversed(self.checkpoints.items()):
            remaining = [run[checkpoint] for run in self.history if checkpoint in run]
            if len(remaining) >= 3:
                elapsed = now - reached_at
                typical = median(remaining)
                if elapsed < typical:
                    return math.ceil(typical - elapsed)
                break

        slice_started = self.checkpoints.get("slicing")
        observed_at = self.checkpoints.get(f"slice:{slice_percent}")
        if slice_started is not None and observed_at is not None and 10 <= slice_percent < 100:
            elapsed = now - slice_started
            if elapsed >= 2:
                # Orca's milestones are not evenly spaced in time. Keep this
                # estimate provisional and allow it to grow during a stall.
                return max(1, math.ceil(elapsed * (100 - slice_percent) / slice_percent))
        return None

    def finish(self) -> tuple[float, dict[str, float]]:
        finished = time.monotonic()
        return finished - self.started, {
            checkpoint: finished - reached_at for checkpoint, reached_at in self.checkpoints.items()
        }
