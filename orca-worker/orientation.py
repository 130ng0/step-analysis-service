"""Fit the model to the bed and estimate when flipping reduces support."""

from pathlib import Path
import struct

import numpy as np
import trimesh

from slice_rotations import SLICE_ROTATIONS


_STL_TRIANGLE = np.dtype([
    ("normal", "<f4", (3,)),
    ("vertices", "<f4", (3, 3)),
    ("attribute", "<u2"),
])
_MAX_SAMPLES = 32_768
_BLOCK_SIZE = 65_536
_BED_TOLERANCE_MM = 0.05
_MIN_CONTACT_MM2 = 1.0
_MAX_SUPPORT_RATIO = 0.70
_OVERHANG_Z = np.sqrt(0.5)


def _binary_stl(path):
    with path.open("rb") as source:
        header = source.read(84)
    if len(header) != 84:
        return None
    count = struct.unpack_from("<I", header, 80)[0]
    if not count or path.stat().st_size != 84 + count * _STL_TRIANGLE.itemsize:
        return None
    return header, np.memmap(path, mode="r", offset=84, dtype=_STL_TRIANGLE, shape=(count,))


def _score(vertices, bottom, top):
    heights = vertices[:, :, 2]
    centre_z = heights.mean(axis=1)
    cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    projected_area = np.abs(cross[:, 2]) * 0.5
    steep = np.abs(cross[:, 2]) > np.linalg.norm(cross, axis=1) * _OVERHANG_Z
    downward = cross[:, 2] < 0
    bottom_contact = downward & (heights.max(axis=1) - bottom <= _BED_TOLERANCE_MM)
    top_contact = ~downward & (top - heights.min(axis=1) <= _BED_TOLERANCE_MM)

    # This estimates exposed support by projected overhang area and distance
    # from the bed. It does not model occlusion or generate support geometry.
    original = np.sum(projected_area[steep & downward & ~bottom_contact]
                      * (centre_z - bottom)[steep & downward & ~bottom_contact])
    flipped = np.sum(projected_area[steep & ~downward & ~top_contact]
                     * (top - centre_z)[steep & ~downward & ~top_contact])
    return original, flipped, np.sum(projected_area[top_contact])


def build_volume(printer: dict) -> np.ndarray:
    corners = np.array([point.split("x") for point in printer["printable_area"]], dtype=float)
    width, depth = np.ptp(corners, axis=0)
    return np.array([width, depth, float(printer["printable_height"])])


def prepare_orientation(
    source: Path,
    rotated_path: Path,
    volume: np.ndarray,
    *,
    automatic: bool,
    optimize_support: bool,
) -> tuple[Path, str, bool]:
    """Keep the source pose when it fits, then try right-angle turns in automatic mode."""
    stl = _binary_stl(source)
    if stl is None:
        # Also evaluate ASCII STL uploads. Use the same binary representation for
        # the fit and transform, then leave the input file intact.
        binary_path = rotated_path.with_name("normalized.stl")
        try:
            mesh = trimesh.load_mesh(source, file_type="stl", process=False)
            mesh.export(binary_path, file_type="stl")
            stl = _binary_stl(binary_path)
        except (ValueError, TypeError, IndexError):
            pass
        if stl is None:
            return source, "original", False

    header, triangles = stl
    vertices = triangles["vertices"]
    lower = vertices.min(axis=(0, 1))
    upper = vertices.max(axis=(0, 1))
    extents = upper - lower
    if not np.isfinite(extents).all():
        return source, "original", False

    original_fits = bool(np.all(extents <= volume + 1e-4))
    if original_fits:
        orientation = "flipped_x_180" if automatic and optimize_support and _prefer_flip(triangles) else "original"
    elif automatic:
        orientation = next(
            (name for name, axes in SLICE_ROTATIONS.items()
             if np.all(extents[np.abs(axes) - 1] <= volume + 1e-4)),
            None,
        )
        if orientation is None:
            return source, "original", False
    else:
        return source, "original", False

    if orientation == "original":
        return source, orientation, True

    axes = np.array(SLICE_ROTATIONS[orientation])
    order, signs = np.abs(axes) - 1, np.sign(axes)
    # STL has no placement metadata. Give Orca a centered mesh that already
    # rests on Z=0, including when a turn swaps the original Z axis onto X.
    placed_lower = np.minimum(lower[order] * signs, upper[order] * signs)
    offset = placed_lower + extents[order] * np.array([0.5, 0.5, 0.0])
    with rotated_path.open("wb") as target:
        target.write(header)
        for start in range(0, len(triangles), _BLOCK_SIZE):
            block = triangles[start:start + _BLOCK_SIZE].copy()
            block["normal"] = block["normal"][:, order] * signs
            block["vertices"] = block["vertices"][:, :, order] * signs - offset
            block.tofile(target)
    return rotated_path, orientation, True


def _prefer_flip(triangles) -> bool:
    heights = triangles["vertices"][:, :, 2]
    bottom, top = float(heights.min()), float(heights.max())
    if not np.isfinite([bottom, top]).all() or top - bottom <= _BED_TOLERANCE_MM:
        return False

    stride = (len(triangles) + _MAX_SAMPLES - 1) // _MAX_SAMPLES
    vertices = triangles["vertices"][::stride].astype(np.float64)
    original, flipped, contact = _score(vertices, bottom, top)
    return bool(
        np.isfinite([original, flipped, contact]).all()
        and original > 0 and flipped < original * _MAX_SUPPORT_RATIO and contact >= _MIN_CONTACT_MM2
    )
