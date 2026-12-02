from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import requests


class OrcaClientError(Exception):
    pass


ORCA_WORKER_URL = os.getenv("ORCA_WORKER_URL", "http://orca-worker:8090").rstrip("/")
ORCA_WORKER_TIMEOUT = int(os.getenv("ORCA_WORKER_TIMEOUT", "1800"))


def slice_with_worker(
    stl_bytes: bytes,
    stl_filename: str,
    payload: dict[str, Any],
    on_progress: Callable[[int | None], None] | None = None,
) -> dict[str, Any]:
    files = {
        "file": (stl_filename, stl_bytes, "application/octet-stream"),
    }

    orientation_mode = payload.get("orientation_mode", "automatic")
    data = {
        "orientation_mode": orientation_mode,
        "material_profile": str(payload.get("material_profile", "abs")),
        "support_material_type": str(payload.get("support_material_type", "none")),
        "infill_percent": str(payload.get("infill_percent", 20.0)),
        "material_density_g_cm3": str(payload.get("material_density_g_cm3", 0.0)),
        "material_price_eur_per_kg": str(payload.get("material_price_eur_per_kg", 0.0)),
        "support_density_g_cm3": str(payload.get("support_density_g_cm3", 0.0)),
        "support_price_eur_per_kg": str(payload.get("support_price_eur_per_kg", 0.0)),
        "material_display_name": str(payload.get("material_display_name", "")),
        "support_material_display_name": str(payload.get("support_material_display_name", "")),
    }

    for key in ("nozzle_diameter_mm", "layer_height_mm", "perimeter_count", "top_layers", "bottom_layers"):
        if payload.get(key) is not None:
            data[key] = str(payload[key])

    if on_progress is not None:
        data["stream_progress"] = "true"

    deadline = time.monotonic() + ORCA_WORKER_TIMEOUT
    try:
        with requests.post(
            f"{ORCA_WORKER_URL}/slice",
            files=files,
            data=data,
            timeout=ORCA_WORKER_TIMEOUT,
            stream=on_progress is not None,
        ) as response:
            if on_progress is not None and response.headers.get("Content-Type", "").startswith("application/x-ndjson"):
                result = _read_slice_stream(response, on_progress, deadline)
            else:
                result = response.json()

            if response.status_code >= 400 or not result.get("success"):
                details = result.get("details") or result.get("detail") or result.get("error")
                raise OrcaClientError(f"orca worker failed: {details or response.status_code}")
    except (ValueError, AttributeError) as exc:
        raise OrcaClientError("invalid worker response") from exc
    except requests.RequestException as exc:
        raise OrcaClientError(f"orca worker request failed: {exc}") from exc

    if orientation_mode == "original" and (result.get("applied_slicer_settings") or {}).get("orientation_mode") != "original":
        raise OrcaClientError("orca worker did not confirm original orientation")
    return result


def _read_slice_stream(response, on_progress, deadline):
    for line in response.iter_lines():
        if time.monotonic() >= deadline:
            raise OrcaClientError("orca worker request timed out")
        if not line:
            continue
        message = json.loads(line)
        if "result" in message:
            return message["result"]
        if "total_percent" in message or message.get("heartbeat"):
            on_progress(message.get("total_percent"))
    raise OrcaClientError("orca worker closed the progress stream without a result")
