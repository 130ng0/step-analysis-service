import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from orientation import _binary_stl, prepare_orientation
from slice_rotations import SLICE_ROTATIONS


class FitOrientationTest(TestCase):
    def test_prefers_the_source_pose_and_turns_either_long_axis_to_x(self):
        cases = (
            ((790, 490, 490), True, "original", True),
            ((500, 800, 500), True, "rotated_z_90", True),
            ((500, 500, 800), True, "rotated_y_90", True),
            ((500, 800, 500), False, "original", False),
            ((500, 500, 800), False, "original", False),
            ((801, 490, 490), True, "original", False),
        )
        for dimensions, automatic, expected, fits in cases:
            with self.subTest(dimensions=dimensions, automatic=automatic), TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "input.stl"
                source.write_bytes(
                    bytes(80) + struct.pack("<I12fH", 1, 0, 0, 1, 0, 0, 0, *dimensions, 0, 1, 0, 0)
                )
                volume = np.array([800, 500, 500])
                output, orientation, model_fits = prepare_orientation(
                    source, root / "rotated.stl", volume, automatic=automatic, optimize_support=False,
                )
                self.assertEqual((orientation, model_fits), (expected, fits))
                if fits and orientation != "original":
                    _, triangles = _binary_stl(output)
                    axes = np.array(SLICE_ROTATIONS[orientation])
                    vertices = triangles["vertices"][0].copy()
                    del triangles
                    self.assertTrue(np.all(np.ptp(vertices, axis=0) <= volume))
                    self.assertEqual(vertices[:, 2].min(), 0)
                    np.testing.assert_array_equal(vertices[:, :2].min(axis=0) + vertices[:, :2].max(axis=0), [0, 0])
                    np.testing.assert_array_equal(
                        vertices[1] - vertices[0], np.array(dimensions)[np.abs(axes) - 1] * np.sign(axes),
                    )
