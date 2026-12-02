from __future__ import annotations

import asyncio
import json
import math
import os
import re
import tempfile
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from orca_progress import run_orca
from orientation import build_volume, prepare_orientation
from profile_loader import ProfileLoaderError, select_profile_set
from resolve_profiles import ResolveProfilesError, load_json, resolve_profile_set, write_json

app = FastAPI(title="Orca Worker API", version="2.3.9")

ORCA_PATH = "/opt/orca/squashfs-root/AppRun"
FILAMENT_DIAMETER_MM_DEFAULT = 1.75
GCODE_EXTRUSION_COMMAND = re.compile(r"^(G0?[0-3]|G92|M8[23])(?=\s|[A-Z]|$)", re.IGNORECASE)
GCODE_WORD = re.compile(r"([A-Z])([+-]?(?:\d+\.?\d*|\.\d+))")
SUPPORT_ROLES = {"Support", "Support interface"}


class OrcaSliceError(Exception):
    pass


def _oom_kill_count() -> int | None:
    try:
        counters = dict(line.split() for line in Path("/sys/fs/cgroup/memory.events").read_text().splitlines())
        return int(counters["oom_kill"])
    except (OSError, KeyError, ValueError):
        return None


@app.get("/health")
def health():
    return {"status": "ok", "orca_slicer_version": os.getenv("ORCA_SLICER_VERSION")}


@app.post("/slice")
async def slice_model(
    file: UploadFile = File(...),
    material_profile: Literal["abs", "abs_cf", "abs_esd", "asa", "pc", "pc_cf", "pc_fr", "tpu"] = Form(default="abs"),
    support_material_type: Literal["none", "breakaway", "hips", "soluble"] = Form(default="none"),
    orientation_mode: Literal["automatic", "original"] = Form(default="automatic"),
    infill_percent: float = Form(default=20.0),
    perimeter_count: Optional[int] = Form(default=None),
    top_layers: Optional[int] = Form(default=None),
    bottom_layers: Optional[int] = Form(default=None),
    material_density_g_cm3: float = Form(default=0.0),
    material_price_eur_per_kg: float = Form(default=0.0),
    support_density_g_cm3: float = Form(default=0.0),
    support_price_eur_per_kg: float = Form(default=0.0),
    material_display_name: str = Form(default=""),
    support_material_display_name: str = Form(default=""),
    nozzle_diameter_mm: Optional[Literal["0.4", "0.6"]] = Form(default=None),
    layer_height_mm: Optional[float] = Form(default=None, gt=0, allow_inf_nan=False),
    stream_progress: bool = Form(default=False),
):
    filename = file.filename or "model.stl"
    suffix = os.path.splitext(filename)[1].lower()

    if suffix != ".stl":
        raise HTTPException(status_code=400, detail="Only STL files are currently supported for Orca slicing")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    slice_options = dict(
        material_profile=material_profile,
        support_material_type=support_material_type,
        orientation_mode=orientation_mode,
        infill_percent=infill_percent,
        perimeter_count=perimeter_count,
        top_layers=top_layers,
        bottom_layers=bottom_layers,
        material_density_g_cm3=material_density_g_cm3,
        material_price_eur_per_kg=material_price_eur_per_kg,
        support_density_g_cm3=support_density_g_cm3,
        support_price_eur_per_kg=support_price_eur_per_kg,
        material_display_name=material_display_name,
        support_material_display_name=support_material_display_name,
        nozzle_diameter_mm=nozzle_diameter_mm,
        layer_height_mm=layer_height_mm,
    )
    if not stream_progress:
        status, result = await asyncio.to_thread(_slice_result, filename, file_bytes, slice_options)
        return JSONResponse(status_code=status, content=result)
    return StreamingResponse(
        _slice_stream(filename, file_bytes, slice_options),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no"},
    )


async def _slice_stream(filename, file_bytes, slice_options):
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_progress(percent):
        loop.call_soon_threadsafe(queue.put_nowait, percent)

    task = asyncio.create_task(
        asyncio.to_thread(_slice_result, filename, file_bytes, slice_options, on_progress)
    )
    task.add_done_callback(lambda _: queue.put_nowait(None))
    while True:
        try:
            percent = await asyncio.wait_for(queue.get(), timeout=5)
        except asyncio.TimeoutError:
            yield '{"heartbeat":true}\n'
            continue
        if percent is None:
            _, result = await task
            yield json.dumps({"result": result}) + "\n"
            return
        yield json.dumps({"total_percent": percent}) + "\n"


def _slice_result(filename, file_bytes, options, on_progress=None):
    try:
        # Cleanup runs in the same thread as Orca, even if the HTTP client disconnects.
        with tempfile.TemporaryDirectory(prefix="orca-input-") as directory:
            input_path = Path(directory) / "model.stl"
            input_path.write_bytes(file_bytes)
            result = run_orca_with_profiles(str(input_path), on_progress=on_progress, **options)
        return 200, {
            "success": True,
            "filename": filename,
            "method": "slice",
            "material_profile": options["material_profile"],
            "support_material_type": options["support_material_type"],
            "applied_slicer_settings": {
                "infill_percent": options["infill_percent"],
                **result.pop("shell_settings"),
                "orientation": result.pop("orientation"),
                "orientation_mode": options["orientation_mode"],
                "nozzle_diameter_mm": result.pop("nozzle_diameter_mm"),
                "extruder_count": result.pop("extruder_count"),
            },
            **result,
        }

    except (OrcaSliceError, ProfileLoaderError, ResolveProfilesError) as exc:
        return 400, {
            "success": False,
            "error": "SLICE_FAILED",
            "details": str(exc),
            "filename": filename,
        }
    except Exception as exc:
        return 500, {
            "success": False,
            "error": "INTERNAL_SERVER_ERROR",
            "details": str(exc),
            "filename": filename,
        }

def load_filament_metadata(filament_json_path: Path) -> Dict:
    with open(filament_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def first_number(key: str):
        value = data.get(key)
        if isinstance(value, list) and value:
            try:
                return float(str(value[0]).replace(",", "."))
            except Exception:
                return None
        if value is not None:
            try:
                return float(str(value).replace(",", "."))
            except Exception:
                return None
        return None

    def first_text(key: str):
        value = data.get(key)
        if isinstance(value, list) and value:
            return str(value[0])
        if value is not None:
            return str(value)
        return None

    filament_type = first_text("filament_type")
    filament_settings_id = first_text("filament_settings_id")

    density = first_number("filament_density")
    diameter = first_number("filament_diameter")
    cost = first_number("filament_cost")

    # Fallback-Dichten, falls im Profil nichts gepflegt ist
    density_fallback_map = {
        "ABS": 1.09,
        "ABS PRO": 1.09,
        "ABS-CF": 1.04,
        "ABS-CF PRO": 1.04,
        "ABS-ESD": 1.05,
        "ABS-ESD PRO": 1.05,
        "ASA": 1.07,
        "ASA PRO": 1.07,
        "PC": 1.20,
        "PC PRO": 1.20,
        "PC-CF": 1.22,
        "PC-CF PRO": 1.22,
        "PC-FR": 1.23,
        "TPU": 1.2,
        "HIPS": 1.03,
        "NEVO SOLUBLE": 1.20,
    }

    if (density is None or density <= 0) and filament_type:
        density = density_fallback_map.get(filament_type.strip().upper())

    if diameter is None or diameter <= 0:
        diameter = FILAMENT_DIAMETER_MM_DEFAULT

    return {
        "filament_density_g_cm3": density,
        "filament_diameter_mm": diameter,
        "filament_cost_eur_per_kg": cost,
        "filament_type": filament_type,
        "filament_settings_id": filament_settings_id,
        "filament_vendor": first_text("filament_vendor"),
    }


def run_orca_with_profiles(
    stl_path: str,
    material_profile: str,
    support_material_type: str,
    infill_percent: float,
    perimeter_count: int | None,
    top_layers: int | None,
    bottom_layers: int | None,
    material_density_g_cm3: float,
    material_price_eur_per_kg: float,
    support_density_g_cm3: float,
    support_price_eur_per_kg: float,
    material_display_name: str,
    support_material_display_name: str,
    nozzle_diameter_mm: str | None = None,
    orientation_mode: str = "automatic",
    on_progress: Callable[[int], None] | None = None,
    layer_height_mm: float | None = None,
) -> Dict:
    selected = select_profile_set(material_profile, support_material_type, nozzle_diameter_mm)
    dual = bool(selected["support_filament"])

    tmpdir = tempfile.mkdtemp(prefix="orca-run-")
    tmpdir_path = Path(tmpdir)
    output_dir = tmpdir_path / "out"
    profiles_dir = tmpdir_path / "profiles"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        profiles_dir.mkdir(parents=True, exist_ok=True)

        resolved_dir = resolve_profile_set(
            machine_name=selected["machine"],
            process_name=selected["process"],
            filament_name=selected["filament"],
            output_name="profiles",
            support_material_type=support_material_type,
            orientation_mode=orientation_mode,
            infill_percent=infill_percent,
            layer_height_mm=layer_height_mm,
            perimeter_count=perimeter_count,
            top_layers=top_layers,
            bottom_layers=bottom_layers,
            out_base=tmpdir_path,
            dual_model_profile=selected["dual_model_profile"],
            support_filament_name=selected["support_filament"],
        )

        printer_path = resolved_dir / "printer.json"
        process_path = resolved_dir / "process.json"
        filament_path = resolved_dir / "filament.json"

        filament_metadata = load_filament_metadata(filament_path)

        if material_density_g_cm3 and material_density_g_cm3 > 0:
            filament_metadata["filament_density_g_cm3"] = material_density_g_cm3

        if material_price_eur_per_kg and material_price_eur_per_kg > 0:
            filament_metadata["filament_cost_eur_per_kg"] = material_price_eur_per_kg

        if material_display_name:
            filament_metadata["filament_type"] = material_display_name

        support_path = resolved_dir / "support.json"
        support_filament_metadata = load_filament_metadata(support_path) if dual else dict(filament_metadata)

        if support_density_g_cm3 and support_density_g_cm3 > 0:
            support_filament_metadata["filament_density_g_cm3"] = support_density_g_cm3

        if support_price_eur_per_kg and support_price_eur_per_kg > 0:
            support_filament_metadata["filament_cost_eur_per_kg"] = support_price_eur_per_kg

        if support_material_display_name:
            support_filament_metadata["filament_type"] = support_material_display_name

        volume = build_volume(load_json(printer_path))
        slice_input, orientation, model_fits = prepare_orientation(
            Path(stl_path), tmpdir_path / "rotated.stl", volume,
            automatic=orientation_mode == "automatic",
            optimize_support=support_material_type != "none",
        )

        cmd = [
            ORCA_PATH,
            "--load-settings", f"{printer_path};{process_path}",
            "--load-filaments", f"{filament_path};{support_path}" if dual else str(filament_path),
            "--outputdir", str(output_dir),
            "--orient", "0",
            *(["--arrange", "1"] if orientation_mode == "original" else []),
            "--slice", "0",
            str(slice_input),
        ]

        process = load_json(process_path)
        fit_adjustments = []
        for attempt in range(3):
            oom_before = _oom_kill_count()
            proc = run_orca(cmd, tmpdir_path / f"progress-{attempt}.fifo", on_progress)
            if proc.returncode == 0 or not model_fits:
                break
            if "No object is fully inside the print volume" in proc.stderr and int(process.get("skirt_loops", 0)):
                process["skirt_loops"] = "0"
                fit_adjustments.append("remove_skirt")
            elif "last layer exceeds the maximum build volume height" in proc.stderr and process.get("precise_z_height") != "1":
                process["precise_z_height"] = "1"
                fit_adjustments.append("precise_z_height")
            else:
                break
            write_json(process_path, process)

        if proc.returncode == -9:
            oom_after = _oom_kill_count()
            if oom_before is not None and oom_after is not None and oom_after > oom_before:
                raise OrcaSliceError("Orca was terminated during slicing (SIGKILL). The container recorded an out-of-memory kill.")
            raise OrcaSliceError("Orca was terminated during slicing (SIGKILL). Check the worker's memory limit and logs.")
        if proc.returncode != 0:
            raise OrcaSliceError(
                f"Orca failed with code {proc.returncode}\n"
                f"STDOUT:\n{proc.stdout}\n"
                f"STDERR:\n{proc.stderr}"
            )

        gcode_path = output_dir / "plate_1.gcode"
        if not gcode_path.exists():
            raise OrcaSliceError("plate_1.gcode was not generated")

        result = parse_gcode(
            str(gcode_path),
            filament_metadata=filament_metadata,
            support_filament_metadata=support_filament_metadata,
            dual_extruder=dual,
        )

        result["shell_settings"] = {
            "perimeter_count": int(process["wall_loops"]),
            "top_layers": int(process["top_shell_layers"]),
            "bottom_layers": int(process["bottom_shell_layers"]),
            "layer_height_mm": float(process["layer_height"]),
            "fit_adjustments": fit_adjustments,
        }
        result.update(orientation=orientation, nozzle_diameter_mm=selected["nozzle_diameter_mm"], extruder_count=2 if dual else 1)
        return result

    finally:
        # Job artefacts must never remain on the Orca service, regardless of
        # success or failure. This includes generated profiles, G-code and all
        # other per-run files.
        shutil.rmtree(tmpdir, ignore_errors=True)


def _split_csv_header_values(raw: str) -> List[str]:
    return [x.strip().strip('"') for x in raw.replace(";", ",").split(",") if x.strip()]


def _parse_header_list(raw: str, cast=float) -> List:
    values = []
    for item in _split_csv_header_values(raw):
        try:
            values.append(cast(item))
        except Exception:
            pass
    return values


def parse_gcode(
    gcode_path: str,
    filament_metadata: Dict | None = None,
    support_filament_metadata: Dict | None = None,
    *,
    dual_extruder: bool = False,
) -> Dict:
    filament_metadata = filament_metadata or {}
    support_filament_metadata = support_filament_metadata or filament_metadata
    if dual_extruder:
        return _parse_dual_gcode(gcode_path, filament_metadata, support_filament_metadata)

    current_role = "unknown"
    relative_extrusion = True
    extrusion_position = 0.0

    total_filament_mm = None
    total_filament_cm3 = None
    total_weight_g_from_header = None
    total_cost_from_header = None
    print_time_min = None

    gcode_filament_density = None
    gcode_filament_diameter = None
    gcode_filament_cost_per_kg = None
    gcode_filament_type = None

    deposited_mm = 0.0
    support_mm = 0.0

    with open(gcode_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()

            if s.startswith("; filament used [mm] ="):
                try:
                    total_filament_mm = float(s.split("=", 1)[1].strip())
                except Exception:
                    pass

            elif s.startswith("; filament used [cm3] ="):
                try:
                    total_filament_cm3 = float(s.split("=", 1)[1].strip())
                except Exception:
                    pass

            elif s.startswith("; total filament used [g] ="):
                try:
                    total_weight_g_from_header = float(s.split("=", 1)[1].strip())
                except Exception:
                    pass

            elif s.startswith("; total filament cost ="):
                try:
                    total_cost_from_header = float(s.split("=", 1)[1].strip())
                except Exception:
                    pass

            elif s.startswith("; estimated printing time (normal mode) ="):
                raw = s.split("=", 1)[1].strip()
                print_time_min = _parse_time_to_minutes(raw)

            elif s.startswith("; filament_density ="):
                try:
                    value = float(s.split("=", 1)[1].strip().strip('"'))
                    if value > 0:
                        gcode_filament_density = value
                except Exception:
                    pass

            elif s.startswith("; filament_diameter ="):
                try:
                    value = float(s.split("=", 1)[1].strip().strip('"'))
                    if value > 0:
                        gcode_filament_diameter = value
                except Exception:
                    pass

            elif s.startswith("; filament_cost ="):
                try:
                    value = float(s.split("=", 1)[1].strip().strip('"'))
                    if value > 0:
                        gcode_filament_cost_per_kg = value
                except Exception:
                    pass

            elif s.startswith("; filament_type ="):
                gcode_filament_type = s.split("=", 1)[1].strip().strip('"')

            elif s.startswith(";TYPE:"):
                current_role = s.split(":", 1)[1].strip()

            else:
                command_match = GCODE_EXTRUSION_COMMAND.match(s)
                if command_match is None:
                    continue
                command = command_match[1].upper()
                if command in ("M82", "M83"):
                    relative_extrusion = command == "M83"
                    continue

                arguments = s[command_match.end():].partition(";")[0].upper()
                if "E" not in arguments:
                    continue
                words = dict(GCODE_WORD.findall(arguments))
                if "E" not in words:
                    continue
                e_value = float(words["E"])
                if command == "G92":
                    extrusion_position = e_value
                    continue

                delta_e = e_value if relative_extrusion else e_value - extrusion_position
                extrusion_position += delta_e
                # Extruder-only moves include retract, unretract and priming. A full
                # circle can deposit material without changing the XY endpoint.
                has_path = "X" in words or "Y" in words
                if command in ("G2", "G02", "G3", "G03"):
                    has_path = has_path or "I" in words or "J" in words
                if delta_e > 0 and has_path:
                    deposited_mm += delta_e
                    if current_role in SUPPORT_ROLES:
                        support_mm += delta_e

    if total_filament_mm is None:
        total_filament_mm = deposited_mm

    model_density_g_cm3 = filament_metadata.get("filament_density_g_cm3") or gcode_filament_density
    model_diameter_mm = filament_metadata.get("filament_diameter_mm") or gcode_filament_diameter or FILAMENT_DIAMETER_MM_DEFAULT
    model_cost_per_kg = filament_metadata.get("filament_cost_eur_per_kg") or gcode_filament_cost_per_kg
    model_material_name = (
        filament_metadata.get("filament_type")
        or filament_metadata.get("filament_settings_id")
        or gcode_filament_type
        or "unknown"
    )

    support_density_g_cm3 = support_filament_metadata.get("filament_density_g_cm3") or model_density_g_cm3
    support_cost_per_kg = support_filament_metadata.get("filament_cost_eur_per_kg") or model_cost_per_kg
    support_material_name = (
        support_filament_metadata.get("filament_type")
        or support_filament_metadata.get("filament_settings_id")
        or model_material_name
    )

    if total_filament_cm3 is None and total_filament_mm is not None:
        radius_cm = (model_diameter_mm / 10.0) / 2.0
        length_cm = total_filament_mm / 10.0
        total_filament_cm3 = math.pi * (radius_cm ** 2) * length_cm

    # The slicer's aggregate is rounded and can be slightly smaller than the
    # sum of individual extrusion moves.
    support_mm = min(support_mm, total_filament_mm)
    model_mm = total_filament_mm - support_mm

    support_cm3 = 0.0
    model_cm3 = 0.0
    if total_filament_mm and total_filament_mm > 0 and total_filament_cm3 is not None:
        support_ratio = support_mm / total_filament_mm
        model_ratio = model_mm / total_filament_mm
        support_cm3 = total_filament_cm3 * support_ratio
        model_cm3 = total_filament_cm3 * model_ratio

    return _filament_result(
        print_time_min, model_mm, support_mm, model_cm3, support_cm3,
        (model_density_g_cm3, model_cost_per_kg, model_material_name),
        (support_density_g_cm3, support_cost_per_kg, support_material_name),
        support_tool=0,
    )


def _parse_dual_gcode(gcode_path, filament_metadata, support_metadata):
    # Orca writes authoritative per-filament totals near the end of the file.
    # Reading just the footer avoids scanning millions of individual moves.
    with open(gcode_path, "rb") as gcode:
        size = gcode.seek(0, os.SEEK_END)
        gcode.seek(max(0, size - 1024 * 1024))
        footer = gcode.read().decode("utf-8", errors="replace")
    fields = dict(re.findall(r"^; ([^=\r\n]+?)\s*=\s*([^\r\n]+)", footer, re.MULTILINE))

    def amounts(key):
        raw = fields.get(key)
        if raw is None:
            return None
        try:
            values = [float(value) for value in raw.split(",")]
        except ValueError:
            raise OrcaSliceError(f"Invalid dual-extruder G-code total: {key}") from None
        if len(values) != 2 or any(value < 0 or not math.isfinite(value) for value in values):
            raise OrcaSliceError(f"Expected two per-filament G-code totals for {key}")
        return values

    lengths = amounts("filament used [mm]")
    if lengths is None:
        raise OrcaSliceError("Dual-extruder G-code is missing per-filament lengths")
    volumes = amounts("filament used [cm3]")
    if volumes is None:
        diameters = [metadata.get("filament_diameter_mm") or FILAMENT_DIAMETER_MM_DEFAULT
                     for metadata in (filament_metadata, support_metadata)]
        volumes = [length * math.pi * (diameter / 2) ** 2 / 1000 for length, diameter in zip(lengths, diameters)]

    def material(metadata):
        return (metadata.get("filament_density_g_cm3"), metadata.get("filament_cost_eur_per_kg"),
                metadata.get("filament_type") or metadata.get("filament_settings_id") or "unknown")

    return _filament_result(
        _parse_time_to_minutes(fields.get("estimated printing time (normal mode)", "")),
        *lengths, *volumes, material(filament_metadata), material(support_metadata), support_tool=1,
    )


def _filament_result(print_time_min, model_mm, support_mm, model_cm3, support_cm3, model, support, support_tool):
    model_density_g_cm3, model_cost_per_kg, model_material_name = model
    support_density_g_cm3, support_cost_per_kg, support_material_name = support
    model_g = model_cm3 * model_density_g_cm3 if (model_cm3 and model_density_g_cm3) else 0.0
    support_g = support_cm3 * support_density_g_cm3 if (support_cm3 and support_density_g_cm3) else 0.0

    model_cost = (model_g / 1000.0) * model_cost_per_kg if (model_g and model_cost_per_kg) else 0.0
    support_cost = (support_g / 1000.0) * support_cost_per_kg if (support_g and support_cost_per_kg) else 0.0

    total_weight_g = model_g + support_g
    total_cost = model_cost + support_cost

    tools = [
        {
            "tool": 0,
            "role": "model",
            "material": model_material_name,
            "filament_length_mm": round(model_mm, 2),
            "filament_volume_cm3": round(model_cm3, 3),
            "filament_weight_g": round(model_g, 3),
            "material_cost_eur": round(model_cost, 2),
        }
    ]

    if support_mm > 0:
        tools.append(
            {
                "tool": support_tool,
                "role": "support",
                "material": support_material_name,
                "filament_length_mm": round(support_mm, 2),
                "filament_volume_cm3": round(support_cm3, 3),
                "filament_weight_g": round(support_g, 3),
                "material_cost_eur": round(support_cost, 2),
            }
        )

    return {
        "print_time_minutes": int(print_time_min or 0),
        "print_time_hours": round((print_time_min or 0) / 60.0, 4),
        "filament_length_mm_total": round(model_mm + support_mm, 3),
        "filament_volume_cm3_total": round(model_cm3 + support_cm3, 3),
        "filament_weight_g_total": round(total_weight_g, 3),
        "material_cost_eur_total": round(total_cost, 2),
        "model_filament_length_mm": round(model_mm, 3),
        "support_filament_length_mm": round(support_mm, 3),
        "model_filament_volume_cm3": round(model_cm3, 3),
        "support_filament_volume_cm3": round(support_cm3, 3),
        "model_filament_weight_g": round(model_g, 3),
        "support_filament_weight_g": round(support_g, 3),
        "model_material_cost_eur": round(model_cost, 2),
        "support_material_cost_eur": round(support_cost, 2),
        "tools": tools,
        "gcode_generated": True,
    }


def _parse_time_to_minutes(raw: str) -> int | None:
    total = 0
    matches = re.findall(r"(\d+)\s*([dhms])", raw.lower())
    if not matches:
        return None
    for value, unit in matches:
        n = int(value)
        if unit == "d":
            total += n * 24 * 60
        elif unit == "h":
            total += n * 60
        elif unit == "m":
            total += n
        elif unit == "s":
            total += math.ceil(n / 60)
    return total
