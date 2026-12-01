"""Right-handed slice rotations, shared with the static preview renderer."""

# Each signed number selects one source coordinate (X=1, Y=2, Z=3)
# for the corresponding output axis. Keep the bed-plane turn first.
SLICE_ROTATIONS = {
    "original": (1, 2, 3),
    "rotated_z_90": (-2, 1, 3),
    "rotated_y_90": (3, 2, -1),
    "rotated_x_90": (1, -3, 2),
    "rotated_xyz": (2, 3, 1),
    "rotated_xzy": (3, 1, 2),
    "flipped_x_180": (1, -2, -3),
}
