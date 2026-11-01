"""ORB + RANSAC next-best-view simulation -- built from scratch on raw PyBullet.

Same scene / IK / collision / camera environment, Fibonacci-hemisphere
sampling and coarse->refine search loop as ``clip_sim.py``. The only thing
that changes is the SCORING METHOD: instead of CLIP embedding cosine
similarity, candidate viewpoints are scored with classical ORB keypoint
matching, verified geometrically with RANSAC.

The only external inputs are FACTS about the physical lab setup, not code:
  - the UR5e robot description files (assets/steve_description/);
  - the joint names, home pose, robot/table/workpiece positions and camera
    mounting offset of the real rig.

How the scoring methods in this repo differ:
  - CLIP (clip_sim.py): one global, learned, semantic embedding per image,
    compared with cosine similarity. No keypoints, no RANSAC.
  - ZNCC + color-MAE (next_best_view_3stage.py): raw pixel
    value comparison (correlation + absolute error), no features at all.
  - THIS FILE (ORB + RANSAC): local keypoints (ORB -- Oriented FAST +
    Rotated BRIEF), matched with a Hamming-distance brute-force matcher and
    Lowe's ratio test, then geometrically verified by fitting a homography
    with RANSAC and counting inliers. Fully CLASSICAL -- no learned model
    anywhere in the scoring path.

Requirements:

    pip install pybullet numpy pillow opencv-python trimesh matplotlib plyfile

trimesh is used to convert the workpiece .ply into a .obj pybullet can load
(pybullet's mesh loader wants .obj/.stl, not .ply) for objects with no real
scan texture. plyfile is used instead, when a same-stem "<name>_0.jpg" scan
texture sits next to the .ply, to parse that vendor's multi-texture .ply
layout directly and bake real UV-mapped color into the .obj (trimesh's
generic .ply reader does not understand that layout and silently drops it).
opencv-python
(``cv2``) provides the ORB detector, the descriptor matcher, and the RANSAC
homography fit -- no learned/pretrained weights of any kind are downloaded
or required.

After the next-best-view search, this script also connects several of the
best, spread-out candidate viewpoints into one collision-free motion plan
(joint-space interpolation, with randomized detour waypoints when the direct
path collides) and renders the sampled hemisphere + planned route as a plot
(see motion_planning.py -- generic, shared with clip_sim.py). Pass --no-motion-plan to skip that step.

Usage (run from the repository root -- paths below default to this project's layout;
override with --robot-urdf / --workpiece-ply / --repo-root if yours differs):

    python simulation/orb_sim.py --headless
    python simulation/orb_sim.py --headless --target-image path\\to\\photo.png
    python simulation/orb_sim.py --gui --setup-pause 4 --view-delay 0.4   # watch it live
    python simulation/orb_sim.py --headless --num-best-views 8 --no-motion-plan

Run `python simulation/orb_sim.py --help` for every option.

Troubleshooting note (since this was written and reviewed without a live
PyBullet install to test against): if robot loading fails with a
message about a missing mesh file, double check --repo-root points at the
folder that contains `assets/steve_description/`. If IK never finds a
reachable pose, try `--gui` to see the scene and confirm the workpiece is
inside the robot's reach. If ORB similarity is 0.0 for every candidate, try
raising --orb-features or lowering --min-good-matches -- a flat/low-texture
workpiece render can be genuinely short on the corner-like features ORB
needs (this is an honest limitation of classical keypoints, not a bug).
"""

from __future__ import annotations

import os

# pybullet and opencv/numpy (via MKL) each bundle their own OpenMP runtime on
# Windows, which conflicts at import time ("OMP: Error #15 ..."). This has to
# be set before those libraries are imported, not just before running python.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image

import motion_planning


# ---------------------------------------------------------------------------
# Physical facts about the real rig (positions, joint names, camera mount).
# Identical to clip_sim.py -- these are measurements, not an algorithm, and
# both scripts share the same simulated scene.
# ---------------------------------------------------------------------------

TABLE_TOP_Z = 0.75
ROBOT_BASE_XYZ = (0.0, 0.0, TABLE_TOP_Z)
DEFAULT_WORKPIECE_XY = (0.45, -0.10)
WORKPIECE_BASE_XYZ = (DEFAULT_WORKPIECE_XY[0], DEFAULT_WORKPIECE_XY[1], TABLE_TOP_Z)
TABLE_HALF_EXTENTS = (0.9, 0.9, 0.025)
TABLE_CENTER_XYZ = (0.25, 0.0, TABLE_TOP_Z - TABLE_HALF_EXTENTS[2])

ARM_JOINT_ORDER = [
    "ur5e_shoulder_pan_joint",
    "ur5e_shoulder_lift_joint",
    "ur5e_elbow_joint",
    "ur5e_wrist_1_joint",
    "ur5e_wrist_2_joint",
    "ur5e_wrist_3_joint",
]

HOME_JOINT_POSITIONS_RAD = {
    "ur5e_shoulder_pan_joint": 0.0,
    "ur5e_shoulder_lift_joint": -1.57,
    "ur5e_elbow_joint": 1.57,
    "ur5e_wrist_1_joint": -1.57,
    "ur5e_wrist_2_joint": -1.57,
    "ur5e_wrist_3_joint": 0.0,
}

CAMERA_PARENT_LINK_NAME = "ur5e_wrist_3_link"
END_EFFECTOR_LINK_NAME = "ur5e_tool0"

# Links/joints to keep from the raw URDF (arm + wrist camera mount only --
# the raw file also has a Robotiq gripper whose mesh paths point at another
# machine's filesystem and are not needed for this camera-only task).
KEPT_LINK_NAMES = {
    "world",
    "ur5e_base_link",
    "ur5e_base_link_inertia",
    "ur5e_shoulder_link",
    "ur5e_upper_arm_link",
    "ur5e_forearm_link",
    "ur5e_wrist_1_link",
    "ur5e_wrist_2_link",
    "ur5e_wrist_3_link",
    "ur5e_ft_frame",
    "ur5e_base",
    "ur5e_flange",
    "ur5e_tool0",
}
KEPT_JOINT_NAMES = {
    "ur5e_base_joint",
    "ur5e_base_link-base_link_inertia",
    "ur5e_shoulder_pan_joint",
    "ur5e_shoulder_lift_joint",
    "ur5e_elbow_joint",
    "ur5e_wrist_1_joint",
    "ur5e_wrist_2_joint",
    "ur5e_wrist_3_joint",
    "ur5e_wrist_3_link-ft_frame",
    "ur5e_base_link-base_fixed_joint",
    "ur5e_wrist_3-flange",
    "ur5e_flange-tool0",
}

# The robot base physically sits on the table by design -- that contact is
# expected, not a collision. Anything else touching the table is a real one.
ROBOT_TABLE_ALLOWED_CONTACT_LINKS = {"ur5e_base_link", "ur5e_base_link_inertia", "ur5e_base"}

# Camera intrinsics/extrinsics (physical mount offset from the wrist link,
# and lens numbers) -- also facts about the rig, not an algorithm.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOCAL_LENGTH_MM = 2.0
CAMERA_VERTICAL_APERTURE_MM = 2.453
CAMERA_NEAR = 0.02
CAMERA_FAR = 3.0


def compose_transform(
    translation_xyz: tuple[float, float, float],
    rotation_deg_xyz: tuple[float, float, float],
) -> np.ndarray:
    """4x4 homogeneous transform from an XYZ translation and fixed-axis XYZ Euler angles."""

    roll, pitch, yaw = (math.radians(value) for value in rotation_deg_xyz)
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)
    rx = np.asarray(((1, 0, 0), (0, cx, -sx), (0, sx, cx)), dtype=float)
    ry = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), dtype=float)
    rz = np.asarray(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)), dtype=float)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rz @ ry @ rx
    transform[:3, 3] = np.asarray(translation_xyz, dtype=float)
    return transform


# Physical offset of the camera's optical center from the wrist_3 link frame.
CAMERA_OPTICAL_FROM_PARENT = (
    compose_transform((0.0, 0.0, -0.03), (0.0, 0.0, 90.0))
    @ compose_transform((0.08, 0.0, 0.05), (180.0, -101.46, 0.0))
    @ compose_transform((0.01085, 0.009, 0.021), (-90.0, 0.0, -90.0))
)


def compute_camera_vertical_fov_deg() -> float:
    return math.degrees(
        2.0 * math.atan(CAMERA_VERTICAL_APERTURE_MM / (2.0 * CAMERA_FOCAL_LENGTH_MM))
    )


def _obj_bounding_half_diagonal_m(obj_path: Path) -> float:
    """Half the bounding-box diagonal of an exported .obj's vertices, in
    meters. Used to size the camera's hemisphere-sampling radius to the
    actual object instead of one fixed --radius for every object -- a big
    object (e.g. a tall stuffed toy) sampled at the same fixed distance as a
    small one (e.g. a power drill) puts the camera too close to fit the
    whole object in frame, which is what was producing the cropped,
    hard-to-recognize renders for the larger workpiece."""
    mins = np.array([math.inf, math.inf, math.inf])
    maxs = np.array([-math.inf, -math.inf, -math.inf])
    with open(obj_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.split()
                xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                mins = np.minimum(mins, xyz)
                maxs = np.maximum(maxs, xyz)
    if not np.all(np.isfinite(mins)):
        return 0.0
    return float(np.linalg.norm(maxs - mins) / 2.0)


def recommended_radius_m(object_half_diag_m: float, base_radius_m: float, margin: float = 1.35) -> float:
    """Smallest hemisphere-sampling radius that keeps the whole object inside
    the camera's vertical field of view (plus a margin so it isn't touching
    the frame edge), never smaller than base_radius_m (the user's --radius,
    or its default)."""
    if object_half_diag_m <= 0.0:
        return base_radius_m
    half_vfov_rad = math.radians(compute_camera_vertical_fov_deg() / 2.0)
    min_fit_radius_m = (object_half_diag_m / math.tan(half_vfov_rad)) * margin
    return max(base_radius_m, min_fit_radius_m)


def matrix_to_quat_xyzw(rotation: np.ndarray) -> tuple[float, float, float, float]:
    # Standard rotation-matrix -> quaternion conversion (Shepperd's method).
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return (float(x), float(y), float(z), float(w))


def make_transform(
    position_xyz: tuple[float, float, float],
    quaternion_xyzw: tuple[float, float, float, float],
) -> np.ndarray:
    rotation_flat = p.getMatrixFromQuaternion(quaternion_xyzw)
    rotation = np.asarray(rotation_flat, dtype=float).reshape(3, 3)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(position_xyz, dtype=float)
    return transform


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return vector
    return vector / norm


def look_at_rotation_matrix(camera_position: np.ndarray, target_position: np.ndarray) -> np.ndarray:
    """Rotation whose local +Z axis points from camera_position toward target_position."""

    forward = normalize(np.asarray(target_position, dtype=float) - np.asarray(camera_position, dtype=float))
    world_up = np.asarray((0.0, 0.0, 1.0), dtype=float)
    if abs(float(np.dot(forward, world_up))) > 0.995:
        world_up = np.asarray((0.0, 1.0, 0.0), dtype=float)
    right = normalize(np.cross(world_up, forward))
    up = np.cross(forward, right)
    rotation = np.eye(3, dtype=float)
    rotation[:, 0] = right
    rotation[:, 1] = up
    rotation[:, 2] = forward
    return rotation


# ---------------------------------------------------------------------------
# Asset preparation: fix the URDF's mesh paths and convert the workpiece PLY.
# Identical to clip_sim.py.
# ---------------------------------------------------------------------------


def prepare_arm_only_urdf(source_urdf: Path, output_urdf: Path) -> Path:
    """Rewrite package:// mesh paths to real local paths and drop the gripper.

    The raw URDF references meshes as ``package://steve_description/...``
    (a ROS package URI plain PyBullet cannot resolve) and its gripper links
    use absolute paths from someone else's Docker container. Neither
    resolves on a normal machine. This keeps only the arm + wrist_3 + tool0
    links/joints (KEPT_LINK_NAMES / KEPT_JOINT_NAMES above -- everything
    this eye-in-hand camera task needs) and points every remaining mesh at
    its real local file.
    """

    assets_root = source_urdf.resolve().parents[1]  # .../steve_description
    tree = ET.parse(source_urdf)
    root = tree.getroot()

    for link in list(root.findall("link")):
        if link.get("name") not in KEPT_LINK_NAMES:
            root.remove(link)
            continue
        for mesh in link.iter("mesh"):
            filename = mesh.get("filename", "")
            prefix = "package://steve_description/"
            if filename.startswith(prefix):
                relative = filename[len(prefix):]
                mesh.set("filename", (assets_root / relative).resolve().as_posix())

    for joint in list(root.findall("joint")):
        if joint.get("name") not in KEPT_JOINT_NAMES:
            root.remove(joint)

    output_urdf.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_urdf)
    return output_urdf


def _export_textured_obj(
    source_ply: Path,
    texture_src: Path,
    output_obj: Path,
    unit_scale: float,
    rotation_z_deg: float,
) -> bool:
    """Parse the Artec-Studio multi-texture .ply layout (vertex + face +
    multi_texture_vertex + multi_texture_face) directly and bake it into a
    textured .obj + .mtl. trimesh's generic .ply reader does not understand
    this vendor-specific UV layout and silently drops it -- that is why the
    workpiece previously rendered as one flat placeholder color instead of
    its real scanned texture. Returns True on success (output_obj + a
    same-stem .mtl + a copy of the texture image are written next to each
    other), False if this .ply isn't in that schema or plyfile is missing."""
    try:
        from plyfile import PlyData
    except ImportError:
        print("plyfile not installed (pip install plyfile) -- falling back to flat-color rendering.")
        return False

    ply = PlyData.read(str(source_ply))
    element_names = {el.name for el in ply.elements}
    if not {"vertex", "face", "multi_texture_vertex", "multi_texture_face"} <= element_names:
        return False  # not this vendor's schema -- fall back to the flat trimesh export

    verts = ply["vertex"]
    faces = ply["face"]
    tverts = ply["multi_texture_vertex"]
    tfaces = ply["multi_texture_face"]

    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float64)
    xyz *= unit_scale
    if abs(rotation_z_deg) > 1e-9:
        theta = math.radians(rotation_z_deg)
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        xyz = xyz @ rot.T
    # Same centering convention as the trimesh path: bounding-box midpoint, not
    # centroid of mass, so textured and untextured objects sit consistently.
    xyz -= (xyz.min(axis=0) + xyz.max(axis=0)) / 2.0

    output_obj.parent.mkdir(parents=True, exist_ok=True)
    texture_dst = output_obj.with_name(texture_src.name)
    if texture_dst != texture_src:
        import shutil

        shutil.copyfile(texture_src, texture_dst)

    mtl_path = output_obj.with_suffix(".mtl")
    with open(mtl_path, "w") as f:
        f.write("newmtl workpiece_mat\n")
        f.write("Ka 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\n")
        f.write(f"map_Kd {texture_dst.name}\n")

    with open(output_obj, "w") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        f.write("o workpiece\n")
        for x, y, z in xyz:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in zip(tverts["u"], tverts["v"]):
            f.write(f"vt {u:.6f} {1.0 - v:.6f}\n")
        f.write("usemtl workpiece_mat\n")
        vidx = faces["vertex_indices"]
        tidx = tfaces["texture_vertex_indices"]
        for vi, ti in zip(vidx, tidx):
            f.write(f"f {vi[0]+1}/{ti[0]+1} {vi[1]+1}/{ti[1]+1} {vi[2]+1}/{ti[2]+1}\n")

    return True


def _export_vertex_color_obj(
    source_ply: Path,
    output_obj: Path,
    unit_scale: float,
    rotation_z_deg: float,
    cell_px: int = 4,
) -> bool:
    """Bake per-vertex RGB colours (e.g. the BOP-style Dog mesh obj_000020.ply,
    which stores red/green/blue per vertex and has no texture image) into a
    texture atlas so PyBullet renders the object in its real colours instead
    of one flat placeholder colour. Every face gets its own small cell in the
    atlas, filled with the mean colour of its three vertices, and all three UVs
    of the face point at that cell. Returns True on success, False if the .ply
    has no vertex colours or plyfile/Pillow is missing."""
    try:
        from plyfile import PlyData
        from PIL import Image as _PILImage
    except ImportError:
        print("plyfile/Pillow not installed -- falling back to flat-color rendering.")
        return False

    ply = PlyData.read(str(source_ply))
    verts = ply["vertex"]
    names = verts.data.dtype.names
    if not {"red", "green", "blue"} <= set(names):
        return False

    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float64)
    xyz *= unit_scale
    if abs(rotation_z_deg) > 1e-9:
        theta = math.radians(rotation_z_deg)
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        xyz = xyz @ rot.T
    # Centre in x/y on the bounding-box midpoint, but put the lowest point at z=0 so the
    # object stands ON the table instead of being half sunk into it.
    xyz[:, :2] -= (xyz[:, :2].min(axis=0) + xyz[:, :2].max(axis=0)) / 2.0
    xyz[:, 2] -= xyz[:, 2].min()

    rgb = np.stack([verts["red"], verts["green"], verts["blue"]], axis=1).astype(np.float64)
    faces = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    face_rgb = rgb[faces].mean(axis=1).clip(0, 255).astype(np.uint8)

    n_faces = len(faces)
    grid = int(math.ceil(math.sqrt(n_faces)))
    size = grid * cell_px
    atlas = np.zeros((grid, grid, 3), dtype=np.uint8)
    atlas.reshape(-1, 3)[:n_faces] = face_rgb
    atlas = np.repeat(np.repeat(atlas, cell_px, axis=0), cell_px, axis=1)

    output_obj.parent.mkdir(parents=True, exist_ok=True)
    texture_dst = output_obj.with_name(output_obj.stem + "_vertex_colors.png")
    _PILImage.fromarray(atlas).save(texture_dst)

    idx = np.arange(n_faces)
    rows, cols = idx // grid, idx % grid
    us = (cols * cell_px + cell_px / 2.0) / size
    vs = 1.0 - (rows * cell_px + cell_px / 2.0) / size

    mtl_path = output_obj.with_suffix(".mtl")
    with open(mtl_path, "w") as f:
        f.write("newmtl workpiece_mat\n")
        f.write("Ka 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\n")
        f.write(f"map_Kd {texture_dst.name}\n")

    with open(output_obj, "w") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        f.write("o workpiece\n")
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in xyz))
        f.write("".join(f"vt {u:.6f} {v:.6f}\n" for u, v in zip(us, vs)))
        f.write("usemtl workpiece_mat\n")
        f.write("".join(
            f"f {a+1}/{t+1} {b+1}/{t+1} {c+1}/{t+1}\n" for t, (a, b, c) in enumerate(faces)
        ))
    return True


def prepare_workpiece_obj(
    source_ply: Path,
    output_obj: Path,
    unit_scale: float,
    rotation_z_deg: float,
) -> tuple[Path, bool]:
    """Convert a .ply (optionally gzip-compressed, i.e. .ply.gz) mesh to .obj
    (what pybullet's mesh loader wants), scaled to meters. Returns
    (obj_path, textured): textured is True when a same-stem "<name>_0.jpg"
    scan texture sits next to the source .ply and was successfully baked in
    (real color/detail instead of one flat placeholder color)."""

    original_ply = source_ply
    if source_ply.suffix == ".gz":
        import gzip

        decompressed_ply = output_obj.with_name(source_ply.stem)  # strips ".gz"
        decompressed_ply.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(source_ply, "rb") as compressed, open(decompressed_ply, "wb") as handle:
            handle.write(compressed.read())
        source_ply = decompressed_ply

    output_obj.parent.mkdir(parents=True, exist_ok=True)

    # Clean up any stale companion .mtl left behind by a PREVIOUSLY-loaded
    # textured object that shared this same output path (e.g. work_dir is
    # reused run-to-run) -- otherwise an untextured object loaded next can
    # silently keep referencing the wrong material/texture image.
    stale_mtl = output_obj.with_suffix(".mtl")
    if stale_mtl.exists():
        stale_mtl.unlink()

    # Compute the texture filename from the ORIGINAL .ply name (before any
    # .gz decompression, which relocates the file into the work dir).
    original_name = original_ply.name
    if original_name.endswith(".ply.gz"):
        base_stem = original_name[: -len(".ply.gz")]
    elif original_name.endswith(".ply"):
        base_stem = original_name[: -len(".ply")]
    else:
        base_stem = original_ply.stem
    texture_src = original_ply.with_name(base_stem + "_0.jpg")
    if texture_src.exists():
        if _export_textured_obj(source_ply, texture_src, output_obj, unit_scale, rotation_z_deg):
            return output_obj, True
        # fell through: schema didn't match or plyfile missing -- use flat export below

    # Meshes with per-vertex RGB (e.g. the Dog, obj_000020.ply) -> bake colours into a texture.
    if _export_vertex_color_obj(source_ply, output_obj, unit_scale, rotation_z_deg):
        return output_obj, True

    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - depends on the runtime image
        raise ImportError(
            "Loading the workpiece .ply requires trimesh. Install with:\n"
            "    pip install trimesh"
        ) from exc

    mesh = trimesh.load(source_ply, force="mesh")
    mesh.apply_scale(unit_scale)
    if abs(rotation_z_deg) > 1e-9:
        rotation = trimesh.transformations.rotation_matrix(
            math.radians(rotation_z_deg), (0.0, 0.0, 1.0)
        )
        mesh.apply_transform(rotation)
    # Center the mesh on its own bounding-box centroid so it sits predictably
    # at WORKPIECE_BASE_XYZ instead of wherever the raw scan happened to be.
    mesh.apply_translation(-mesh.bounding_box.centroid)

    mesh.export(output_obj)
    return output_obj, False


# ---------------------------------------------------------------------------
# The simulation itself. Identical scene/IK/collision/camera pipeline to
# clip_sim.py's ClipViewpointSimulation -- only renamed, and (further below)
# scored differently.
# ---------------------------------------------------------------------------


@dataclass
class ViewpointCandidate:
    index: int
    position_xyz: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    azimuth_deg: float
    elevation_deg: float
    radius_m: float


@dataclass
class EvaluatedView:
    candidate: ViewpointCandidate
    joint_positions_rad: list[float]
    image: np.ndarray
    similarity: float  # ORB+RANSAC inlier-ratio score in [0, 1] for this file


class OrbViewpointSimulation:
    """A minimal, from-scratch PyBullet scene: table + UR5e arm + workpiece +
    a wrist-mounted camera, with IK-based reachability checking. Same
    environment as clip_sim.py's ClipViewpointSimulation.
    """

    def __init__(
        self,
        robot_urdf: Path,
        workpiece_ply: Path,
        workpiece_unit_scale: float,
        workpiece_rotation_z_deg: float,
        gui: bool,
        clearance_m: float = 0.01,
        view_delay: float = 0.0,
    ) -> None:
        self.gui = gui
        self.clearance_m = clearance_m
        # When >0 and running with --gui, pause this many seconds after every
        # joint move so a human watching the window can actually see each
        # candidate viewpoint (and each motion-plan waypoint) instead of a blur.
        self.view_delay = view_delay

        self.client_id = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0.0, 0.0, 0.0)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1 if gui else 0)

        work_dir = Path(".orb_sim_generated")
        work_dir.mkdir(exist_ok=True)
        arm_only_urdf = prepare_arm_only_urdf(robot_urdf, work_dir / "ur5e_arm_only.urdf")
        workpiece_obj, workpiece_textured = prepare_workpiece_obj(
            workpiece_ply,
            work_dir / "workpiece.obj",
            workpiece_unit_scale,
            workpiece_rotation_z_deg,
        )
        # Actual object size, so the caller can widen the hemisphere-sampling
        # radius for objects bigger than the fixed default distance can frame.
        self.workpiece_half_diag_m = _obj_bounding_half_diagonal_m(workpiece_obj)

        self.plane_id = p.loadURDF("plane.urdf")
        self._load_table()
        self._load_robot(arm_only_urdf)
        # wrist_3_link -> ... -> tool0 is all FIXED joints in this URDF, so this
        # offset never changes with the arm's configuration. Computing it once
        # lets us convert "where the camera should be" into "where tool0 (the
        # IK end-effector) must go" for any candidate viewpoint.
        self.tool0_from_wrist3 = self._compute_tool0_from_wrist3()
        self._load_workpiece(workpiece_obj, workpiece_textured)
        self.reset_to_home()

        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.2,
                cameraYaw=50.0,
                cameraPitch=-35.0,
                cameraTargetPosition=WORKPIECE_BASE_XYZ,
            )

    # -- scene construction --------------------------------------------------

    def _load_table(self) -> None:
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS)
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=TABLE_HALF_EXTENTS, rgbaColor=[0.8, 0.72, 0.6, 1.0]
        )
        self.table_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=TABLE_CENTER_XYZ,
        )

    def _load_robot(self, arm_only_urdf: Path) -> None:
        self.robot_id = p.loadURDF(
            arm_only_urdf.as_posix(),
            basePosition=ROBOT_BASE_XYZ,
            baseOrientation=(0.0, 0.0, 0.0, 1.0),
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
        )

        self.link_name_to_index: dict[str, int] = {}
        self.arm_joint_name_to_index: dict[str, int] = {}
        self.arm_joint_lower_limits: list[float] = []
        self.arm_joint_upper_limits: list[float] = []

        for joint_index in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, joint_index)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            self.link_name_to_index[link_name] = joint_index
            if info[2] == p.JOINT_REVOLUTE and joint_name in ARM_JOINT_ORDER:
                self.arm_joint_name_to_index[joint_name] = joint_index

        missing = [name for name in ARM_JOINT_ORDER if name not in self.arm_joint_name_to_index]
        if missing:
            raise RuntimeError(f"Missing expected UR5e joints in the loaded URDF: {missing}")
        if CAMERA_PARENT_LINK_NAME not in self.link_name_to_index:
            raise RuntimeError(f"Missing link '{CAMERA_PARENT_LINK_NAME}' in the loaded URDF.")
        if END_EFFECTOR_LINK_NAME not in self.link_name_to_index:
            raise RuntimeError(f"Missing link '{END_EFFECTOR_LINK_NAME}' in the loaded URDF.")

        self.arm_joint_indices = [self.arm_joint_name_to_index[name] for name in ARM_JOINT_ORDER]
        for joint_index in self.arm_joint_indices:
            info = p.getJointInfo(self.robot_id, joint_index)
            lower, upper = float(info[8]), float(info[9])
            if upper <= lower:
                lower, upper = -2.0 * math.pi, 2.0 * math.pi
            self.arm_joint_lower_limits.append(lower)
            self.arm_joint_upper_limits.append(upper)

        self.allowed_table_contact_link_indices = {
            self.link_name_to_index[name]
            for name in ROBOT_TABLE_ALLOWED_CONTACT_LINKS
            if name in self.link_name_to_index
        }

    def _load_workpiece(self, workpiece_obj: Path, textured: bool = False) -> None:
        visual = p.createVisualShape(
            p.GEOM_MESH,
            fileName=workpiece_obj.as_posix(),
            # White tint when textured, so the object's real scanned color/detail
            # (baked into the .obj's .mtl) shows through instead of being dyed by
            # a flat placeholder color.
            rgbaColor=[1.0, 1.0, 1.0, 1.0] if textured else [0.62, 0.70, 0.78, 1.0],
        )
        collision = p.createCollisionShape(p.GEOM_MESH, fileName=workpiece_obj.as_posix())
        self.workpiece_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=WORKPIECE_BASE_XYZ,
            baseOrientation=(0.0, 0.0, 0.0, 1.0),
        )

    # -- robot state ----------------------------------------------------------

    def reset_to_home(self) -> None:
        self.apply_joint_positions([HOME_JOINT_POSITIONS_RAD[name] for name in ARM_JOINT_ORDER])

    def get_joint_positions(self) -> list[float]:
        return [
            float(p.getJointState(self.robot_id, self.arm_joint_name_to_index[name])[0])
            for name in ARM_JOINT_ORDER
        ]

    def apply_joint_positions(self, joint_positions_rad: list[float]) -> None:
        for name, value in zip(ARM_JOINT_ORDER, joint_positions_rad):
            p.resetJointState(self.robot_id, self.arm_joint_name_to_index[name], float(value))
        if self.gui and self.view_delay > 0:
            time.sleep(self.view_delay)

    def get_link_pose(self, link_name: str) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        state = p.getLinkState(self.robot_id, self.link_name_to_index[link_name], computeForwardKinematics=True)
        return np.asarray(state[4], dtype=float), tuple(float(v) for v in state[5])

    def get_camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        parent_position, parent_quat = self.get_link_pose(CAMERA_PARENT_LINK_NAME)
        parent_transform = make_transform(tuple(parent_position), parent_quat)
        optical_transform = parent_transform @ CAMERA_OPTICAL_FROM_PARENT
        return optical_transform[:3, 3], optical_transform[:3, :3]

    def get_workpiece_center(self) -> tuple[float, float, float]:
        lower, upper = p.getAABB(self.workpiece_id)
        return tuple(float((lo + hi) / 2.0) for lo, hi in zip(lower, upper))

    def _compute_tool0_from_wrist3(self) -> np.ndarray:
        wrist3_position, wrist3_quat = self.get_link_pose(CAMERA_PARENT_LINK_NAME)
        tool0_position, tool0_quat = self.get_link_pose(END_EFFECTOR_LINK_NAME)
        wrist3_transform = make_transform(tuple(wrist3_position), wrist3_quat)
        tool0_transform = make_transform(tuple(tool0_position), tool0_quat)
        return np.linalg.inv(wrist3_transform) @ tool0_transform

    def tool0_target_for_camera_pose(
        self,
        camera_position_xyz: tuple[float, float, float],
        camera_orientation_xyzw: tuple[float, float, float, float],
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """Convert a desired CAMERA pose into the tool0 (IK end-effector) target
        that puts the camera there -- IK is solved for tool0, but every
        candidate viewpoint describes where the camera should be, and tool0 is
        a different link, offset from the camera by a fixed transform."""

        camera_transform = make_transform(camera_position_xyz, camera_orientation_xyzw)
        wrist3_desired = camera_transform @ np.linalg.inv(CAMERA_OPTICAL_FROM_PARENT)
        tool0_desired = wrist3_desired @ self.tool0_from_wrist3
        position = tuple(float(v) for v in tool0_desired[:3, 3])
        orientation = matrix_to_quat_xyzw(tool0_desired[:3, :3])
        return position, orientation

    # -- IK, collision, line-of-sight -----------------------------------------

    def solve_ik(
        self,
        target_position_xyz: tuple[float, float, float],
        target_orientation_xyzw: tuple[float, float, float, float],
        seed_joint_positions_rad: list[float],
    ) -> list[float]:
        end_effector_index = self.link_name_to_index[END_EFFECTOR_LINK_NAME]
        joint_ranges = [
            upper - lower
            for lower, upper in zip(self.arm_joint_lower_limits, self.arm_joint_upper_limits)
        ]
        solution = p.calculateInverseKinematics(
            self.robot_id,
            end_effector_index,
            targetPosition=target_position_xyz,
            targetOrientation=target_orientation_xyzw,
            lowerLimits=self.arm_joint_lower_limits,
            upperLimits=self.arm_joint_upper_limits,
            jointRanges=joint_ranges,
            restPoses=seed_joint_positions_rad,
            maxNumIterations=200,
            residualThreshold=1e-5,
        )
        return [float(solution[i]) for i in range(len(ARM_JOINT_ORDER))]

    def is_within_joint_limits(self, joint_positions_rad: list[float]) -> bool:
        return all(
            lower <= value <= upper
            for value, lower, upper in zip(
                joint_positions_rad, self.arm_joint_lower_limits, self.arm_joint_upper_limits
            )
        )

    def has_collision(self) -> bool:
        """True if the arm is in self-collision or touching the table/workpiece."""

        p.performCollisionDetection()
        if p.getContactPoints(bodyA=self.robot_id, bodyB=self.robot_id):
            return True
        # The base sits on the table by design -- ignore contact points on
        # that expected footprint, but still catch anything else (forearm,
        # wrist, camera housing) touching the table.
        for contact in p.getContactPoints(bodyA=self.robot_id, bodyB=self.table_id):
            link_index_on_robot = contact[3]
            if link_index_on_robot not in self.allowed_table_contact_link_indices:
                return True
        # A small amount of overlap with the workpiece itself is expected only
        # when the camera housing is very close to it; anything closer than
        # the clearance margin is rejected the same way as the table check.
        close_to_workpiece = p.getClosestPoints(
            self.robot_id, self.workpiece_id, distance=self.clearance_m
        )
        return bool(close_to_workpiece)

    def has_line_of_sight(self, object_center_xyz: tuple[float, float, float]) -> bool:
        """True if nothing but the workpiece itself sits between the camera and the object."""

        camera_position, _ = self.get_camera_pose()
        hits = p.rayTest(camera_position.tolist(), object_center_xyz)
        if not hits:
            return True
        hit_object_id, _, hit_fraction = hits[0][0], hits[0][1], hits[0][2]
        if hit_object_id in (self.workpiece_id, -1):
            return True
        # Something else (arm, table) was hit well before reaching the object.
        return hit_fraction > 0.97

    # -- camera rendering ------------------------------------------------------

    def capture_camera(self, width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT) -> np.ndarray:
        camera_position, camera_rotation = self.get_camera_pose()
        forward = normalize(camera_rotation[:, 2])
        up = normalize(-camera_rotation[:, 1])
        target = camera_position + forward

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=camera_position.tolist(),
            cameraTargetPosition=target.tolist(),
            cameraUpVector=up.tolist(),
        )
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=compute_camera_vertical_fov_deg(),
            aspect=float(width) / float(height),
            nearVal=CAMERA_NEAR,
            farVal=CAMERA_FAR,
        )
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self.gui else p.ER_TINY_RENDERER
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=renderer,
            lightDirection=(0.0, 0.0, -1.0),
            shadow=0,
        )
        image = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        # look_at_rotation_matrix() makes the camera's +Y point UP, but the view matrix
        # above uses -Y as up (optical convention), so the raw render is rotated 180 deg.
        # Rotate it back so saved/scored images are upright.
        return np.ascontiguousarray(image[::-1, ::-1])

    # -- evaluating one candidate ----------------------------------------------

    def check_reachable(
        self,
        candidate: ViewpointCandidate,
        object_center_xyz: tuple[float, float, float],
        seed_joint_positions_rad: list[float],
    ) -> Optional[list[float]]:
        """Try to reach `candidate` (IK + joint limits + collision + line-of-sight +
        achieved-orientation check), without rendering. Returns the joint
        solution, or None if unreachable."""

        tool0_target_position, tool0_target_orientation = self.tool0_target_for_camera_pose(
            candidate.position_xyz, candidate.orientation_xyzw
        )
        joint_solution = self.solve_ik(
            tool0_target_position, tool0_target_orientation, seed_joint_positions_rad
        )
        if not self.is_within_joint_limits(joint_solution):
            return None

        self.apply_joint_positions(joint_solution)
        if self.has_collision():
            return None
        if not self.has_line_of_sight(object_center_xyz):
            return None
        if not self._achieved_orientation_matches(candidate):
            # 6-DOF IK is asked for this exact camera orientation, but when few
            # full solutions exist near a pose it can satisfy position while
            # drifting far off on orientation -- the resulting image comes out
            # visibly rolled/upside down. Treat that the same as unreachable so
            # the search moves on to the next candidate instead of keeping it.
            return None

        return joint_solution

    def _achieved_orientation_matches(
        self, candidate: ViewpointCandidate, max_roll_deg: float = 45.0
    ) -> bool:
        """True if the camera orientation IK actually achieved (after solving
        for `candidate`) is close enough to what was requested that the image
        won't come out visibly rolled. Compares each pose's local Y axis --
        the same axis capture_camera() negates to get the render's "up"."""

        intended_matrix = np.asarray(p.getMatrixFromQuaternion(candidate.orientation_xyzw)).reshape(3, 3)
        _, achieved_matrix = self.get_camera_pose()
        cos_angle = float(np.clip(np.dot(intended_matrix[:, 1], achieved_matrix[:, 1]), -1.0, 1.0))
        return math.degrees(math.acos(cos_angle)) <= max_roll_deg

    def evaluate_candidate(
        self,
        candidate: ViewpointCandidate,
        object_center_xyz: tuple[float, float, float],
        seed_joint_positions_rad: list[float],
    ) -> Optional[tuple[list[float], np.ndarray]]:
        """Try to reach `candidate`; return (joint_solution, rendered_image) or None."""

        joint_solution = self.check_reachable(candidate, object_center_xyz, seed_joint_positions_rad)
        if joint_solution is None:
            return None

        image = self.capture_camera()
        return joint_solution, image

    def disconnect(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)


# ---------------------------------------------------------------------------
# Candidate sampling (Fibonacci hemisphere -- a standard, public-domain
# sampling formula, not specific to any existing file in this project).
# Identical to clip_sim.py.
# ---------------------------------------------------------------------------


def sample_fibonacci_hemisphere(
    object_center_xyz: tuple[float, float, float],
    count: int,
    radius_m: float,
    min_elevation_deg: float = 15.0,
    max_elevation_deg: float = 80.0,
    azimuth_offset_rad: float = 0.0,
) -> list[ViewpointCandidate]:
    center = np.asarray(object_center_xyz, dtype=float)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    candidates: list[ViewpointCandidate] = []
    for i in range(count):
        # Uniform points on a full sphere, then keep only the upper cap.
        z = 1.0 - 2.0 * (i + 0.5) / count
        polar = math.acos(max(-1.0, min(1.0, z)))
        elevation_deg = 90.0 - math.degrees(polar)
        if not (min_elevation_deg <= elevation_deg <= max_elevation_deg):
            continue
        azimuth = i * golden_angle + azimuth_offset_rad

        elevation = math.radians(elevation_deg)
        horizontal = radius_m * math.cos(elevation)
        position = center + np.asarray(
            (
                horizontal * math.cos(azimuth),
                horizontal * math.sin(azimuth),
                radius_m * math.sin(elevation),
            )
        )
        rotation = look_at_rotation_matrix(position, center)
        candidates.append(
            ViewpointCandidate(
                index=i,
                position_xyz=tuple(float(v) for v in position),
                orientation_xyzw=matrix_to_quat_xyzw(rotation),
                azimuth_deg=math.degrees(azimuth) % 360.0,
                elevation_deg=elevation_deg,
                radius_m=radius_m,
            )
        )
    return candidates


def sample_local_window(
    object_center_xyz: tuple[float, float, float],
    base_candidate: ViewpointCandidate,
    count: int,
    azimuth_window_deg: float,
    elevation_window_deg: float,
    radius_window_m: float,
    start_index: int,
) -> list[ViewpointCandidate]:
    rng = np.random.default_rng(seed=start_index)
    center = np.asarray(object_center_xyz, dtype=float)
    candidates: list[ViewpointCandidate] = []
    for offset in range(count):
        azimuth_deg = base_candidate.azimuth_deg + float(rng.uniform(-azimuth_window_deg, azimuth_window_deg))
        elevation_deg = float(
            np.clip(
                base_candidate.elevation_deg + float(rng.uniform(-elevation_window_deg, elevation_window_deg)),
                5.0,
                85.0,
            )
        )
        radius_m = max(base_candidate.radius_m + float(rng.uniform(-radius_window_m, radius_window_m)), 0.1)

        azimuth = math.radians(azimuth_deg)
        elevation = math.radians(elevation_deg)
        horizontal = radius_m * math.cos(elevation)
        position = center + np.asarray(
            (
                horizontal * math.cos(azimuth),
                horizontal * math.sin(azimuth),
                radius_m * math.sin(elevation),
            )
        )
        rotation = look_at_rotation_matrix(position, center)
        candidates.append(
            ViewpointCandidate(
                index=start_index + offset,
                position_xyz=tuple(float(v) for v in position),
                orientation_xyzw=matrix_to_quat_xyzw(rotation),
                azimuth_deg=azimuth_deg % 360.0,
                elevation_deg=elevation_deg,
                radius_m=radius_m,
            )
        )
    return candidates


# ---------------------------------------------------------------------------
# ORB keypoint matching + RANSAC-verified similarity.
#
# This is the one part of the pipeline that is NOT shared with clip_sim.py --
# everything above this point is the same environment; everything from here
# down is new code, written for this method.
# ---------------------------------------------------------------------------

_ORB_DETECTOR = None
_ORB_DETECTOR_FEATURES = None


def get_orb_detector(n_features: int):
    """A single cached cv2.ORB detector, rebuilt only if n_features changes."""

    global _ORB_DETECTOR, _ORB_DETECTOR_FEATURES
    if _ORB_DETECTOR is None or _ORB_DETECTOR_FEATURES != n_features:
        _ORB_DETECTOR = cv2.ORB_create(nfeatures=n_features)
        _ORB_DETECTOR_FEATURES = n_features
    return _ORB_DETECTOR


def compute_orb_features(image: np.ndarray, n_features: int = 500):
    """Detect ORB keypoints + binary descriptors on an RGB image. Returns
    (keypoints, descriptors); descriptors is None if nothing was found."""

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detector = get_orb_detector(n_features)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors


def orb_ransac_similarity(
    keypoints_a,
    descriptors_a,
    keypoints_b,
    descriptors_b,
    ratio_thresh: float = 0.75,
    ransac_reproj_threshold: float = 5.0,
    min_good_matches: int = 8,
) -> float:
    """Similarity in [0, 1] between two images, from ORB keypoint matching
    verified with RANSAC.

    1. Match descriptors_a -> descriptors_b with a brute-force Hamming
       matcher (ORB descriptors are binary, so Hamming distance is the
       right metric -- not L2).
    2. Keep only matches that pass Lowe's ratio test (the best match must be
       clearly better than the second-best candidate match, not just
       "the least bad of several similar options").
    3. Fit a homography between the surviving point pairs with RANSAC, and
       count how many of them RANSAC accepts as geometric inliers -- this is
       what makes the match trustworthy rather than a coincidental pile of
       locally-similar-looking patches with no consistent overall geometry.

    Score = inliers / good_matches, i.e. "of the matches good enough to
    attempt geometric verification, what fraction actually verified". This
    is 0.0 if there aren't even `min_good_matches` matches to try RANSAC
    with (too few/no keypoints, or nothing matches) -- an honest failure,
    same philosophy as motion_planning.py reporting a genuinely-blocked
    route segment as not collision-free rather than pretending otherwise.
    """

    if descriptors_a is None or descriptors_b is None:
        return 0.0
    if len(keypoints_a) < 2 or len(keypoints_b) < 2:
        return 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = matcher.knnMatch(descriptors_a, descriptors_b, k=2)

    good_matches = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        best, second_best = pair
        if best.distance < ratio_thresh * second_best.distance:
            good_matches.append(best)

    if len(good_matches) < min_good_matches:
        return 0.0

    points_a = np.float32([keypoints_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points_b = np.float32([keypoints_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        points_a, points_b, cv2.RANSAC, ransac_reproj_threshold
    )
    if homography is None or inlier_mask is None:
        return 0.0

    inlier_count = int(inlier_mask.sum())
    return float(np.clip(inlier_count / len(good_matches), 0.0, 1.0))


# ---------------------------------------------------------------------------
# The search: coarse hemisphere pass, then a local refinement pass.
# Same 2-stage structure as clip_sim.py's run_clip_next_best_view -- only
# the per-candidate scoring call changes.
# ---------------------------------------------------------------------------


@dataclass
class OrbScoringParams:
    n_features: int = 500
    ratio_thresh: float = 0.75
    ransac_reproj_threshold: float = 5.0
    min_good_matches: int = 8


def evaluate_and_score(
    sim: OrbViewpointSimulation,
    candidates: list[ViewpointCandidate],
    object_center_xyz: tuple[float, float, float],
    target_image: np.ndarray,
    orb_params: OrbScoringParams,
) -> list[EvaluatedView]:
    target_keypoints, target_descriptors = compute_orb_features(target_image, orb_params.n_features)
    seed = sim.get_joint_positions()
    scored: list[EvaluatedView] = []
    for candidate in candidates:
        result = sim.evaluate_candidate(candidate, object_center_xyz, seed)
        if result is None:
            continue
        joint_solution, image = result
        candidate_keypoints, candidate_descriptors = compute_orb_features(image, orb_params.n_features)
        similarity = orb_ransac_similarity(
            target_keypoints, target_descriptors,
            candidate_keypoints, candidate_descriptors,
            ratio_thresh=orb_params.ratio_thresh,
            ransac_reproj_threshold=orb_params.ransac_reproj_threshold,
            min_good_matches=orb_params.min_good_matches,
        )
        scored.append(EvaluatedView(candidate, joint_solution, image, similarity))
    scored.sort(key=lambda item: item.similarity, reverse=True)
    return scored


def run_orb_next_best_view(
    sim: OrbViewpointSimulation,
    target_image: np.ndarray,
    coarse_count: int,
    refine_count: int,
    radius_m: float,
    orb_params: OrbScoringParams,
    seed: int | None = None,
) -> dict:
    object_center = sim.get_workpiece_center()

    # --seed: random azimuth offset for the coarse Fibonacci pool and a seed-dependent
    # refine window. seed=None reproduces the original deterministic search.
    azimuth_offset_rad = 0.0 if seed is None else float(np.random.default_rng(seed).uniform(0.0, 2.0 * math.pi))
    coarse_candidates = sample_fibonacci_hemisphere(object_center, coarse_count, radius_m, azimuth_offset_rad=azimuth_offset_rad)
    print(f"[Stage 1] Coarse hemisphere search: {len(coarse_candidates)} candidates sampled ...")
    stage1 = evaluate_and_score(sim, coarse_candidates, object_center, target_image, orb_params)
    if not stage1:
        raise RuntimeError(
            "No reachable, collision-free viewpoint found in the coarse pass. "
            "Try --gui to inspect the scene, or widen --radius."
        )
    best1 = stage1[0]
    print(
        f"[Stage 1] Best: index={best1.candidate.index}, az={best1.candidate.azimuth_deg:.1f}, "
        f"el={best1.candidate.elevation_deg:.1f}, orb_similarity={best1.similarity:.3f} "
        f"({len(stage1)}/{coarse_count} reachable)"
    )

    local_candidates = sample_local_window(
        object_center, best1.candidate, refine_count,
        azimuth_window_deg=20.0, elevation_window_deg=15.0, radius_window_m=0.05,
        start_index=10_000 if seed is None else 10_000 + 1_000 * seed,
    )
    print(f"[Stage 2] Local refinement: {len(local_candidates)} candidates sampled ...")
    stage2 = evaluate_and_score(sim, local_candidates, object_center, target_image, orb_params)
    # The refine stage only compares its OWN fresh local samples against each
    # other -- it never checked them against the coarse winner, so a refine
    # pass with no better nearby sample could silently report a worse "final"
    # score than the coarse stage found. Keep whichever of the two is best.
    refine_candidate = stage2[0] if stage2 else None
    best2 = max([best1, refine_candidate], key=lambda ev: ev.similarity) if refine_candidate else best1
    print(
        f"[Stage 2] FINAL: index={best2.candidate.index}, az={best2.candidate.azimuth_deg:.1f}, "
        f"el={best2.candidate.elevation_deg:.1f}, orb_similarity={best2.similarity:.3f} "
        f"({len(stage2)}/{refine_count} reachable)"
    )

    return {
        "object_center_xyz": object_center,
        "stage1_best": best1,
        "seed": seed,
        "azimuth_offset_deg": math.degrees(azimuth_offset_rad),
        "stage1_evaluated": len(stage1),
        "stage1_all": stage1,
        "stage2_best": best2,
        "stage2_evaluated": len(stage2),
        "stage2_all": stage2,
    }


def build_target_image_at(
    sim, object_center: tuple[float, float, float], radius_m: float,
    azimuth_deg: float, elevation_deg: float,
) -> np.ndarray:
    """Render the target from a chosen viewpoint (--target-azimuth/--target-elevation),
    e.g. a side view of the object. Tries the requested view first, then the
    nearest reachable views on a small grid around it."""
    center = np.asarray(object_center, dtype=float)
    grid = []
    for daz in range(-40, 45, 5):
        for del_ in range(0, 35, 5):
            grid.append((azimuth_deg + daz, min(elevation_deg + del_, 85.0)))
    grid.sort(key=lambda ae: math.hypot(ae[0] - azimuth_deg, ae[1] - elevation_deg))
    seed = sim.get_joint_positions()
    for k, (az, el) in enumerate(grid):
        a, e = math.radians(az), math.radians(el)
        position = center + radius_m * np.asarray((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
        rotation = look_at_rotation_matrix(position, center)
        cand = ViewpointCandidate(
            index=-1 - k, position_xyz=tuple(float(v) for v in position),
            orientation_xyzw=matrix_to_quat_xyzw(rotation),
            azimuth_deg=az % 360.0, elevation_deg=el, radius_m=radius_m,
        )
        result = sim.evaluate_candidate(cand, object_center, seed)
        if result is not None:
            print(f"Target view: az={az % 360.0:.1f}, el={el:.1f} (requested {azimuth_deg:.1f}/{elevation_deg:.1f})")
            return result[1]
    raise RuntimeError("No reachable viewpoint near the requested target view; try another --target-azimuth.")


def build_default_target_image(
    sim: OrbViewpointSimulation, object_center: tuple[float, float, float], radius_m: float
) -> np.ndarray:
    """Render a stand-in target from one fixed reference viewpoint (used when
    --target-image is not given, so the script runs end-to-end with no extra
    files). Prefers a moderate, near-eye-level elevation so the target shows
    the object's full silhouette instead of a steep, foreshortened top-down
    view -- the Fibonacci pool's own ordering runs from steepest-down (i=0)
    to shallowest, so just taking the first reachable one biased every
    default target toward a near-top-down look."""

    reference_pool = sample_fibonacci_hemisphere(object_center, count=24, radius_m=radius_m)
    if not reference_pool:
        raise RuntimeError("Could not sample any reference viewpoint for the default target.")
    preferred_elevation_deg = 35.0
    reference_pool = sorted(reference_pool, key=lambda c: abs(c.elevation_deg - preferred_elevation_deg))
    seed = sim.get_joint_positions()
    for reference in reference_pool:
        result = sim.evaluate_candidate(reference, object_center, seed)
        if result is not None:
            return result[1]
    raise RuntimeError(
        "None of the reference viewpoints were reachable; pass --target-image instead."
    )


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent  # repository root


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "From-scratch PyBullet next-best-view simulation scored with ORB "
            "keypoint matching, verified with RANSAC."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Folder that contains assets/steve_description/ and tasks/3d_models/. "
        "Defaults to the repository root (parent of simulation/).",
    )
    parser.add_argument("--robot-urdf", type=Path, default=None, help="Override the robot URDF path.")
    parser.add_argument("--workpiece-ply", type=Path, default=None, help="Override the workpiece .ply path.")
    parser.add_argument("--workpiece-unit-scale", type=float, default=0.001)
    parser.add_argument("--workpiece-rotation-z", type=float, default=0.0)
    parser.add_argument("--headless", action="store_true", default=True, help="Run without a GUI window (default).")
    parser.add_argument("--gui", dest="headless", action="store_false", help="Open the PyBullet GUI window.")
    parser.add_argument("--target-image", type=Path, default=None)
    parser.add_argument("--coarse-count", type=int, default=40)
    parser.add_argument("--refine-count", type=int, default=15)
    parser.add_argument("--radius", type=float, default=0.35, help="Hemisphere sampling radius in meters.")
    parser.add_argument("--orb-features", type=int, default=500, help="Max ORB keypoints per image.")
    parser.add_argument(
        "--ratio-test", type=float, default=0.75,
        help="Lowe's ratio-test threshold (lower = stricter matching).",
    )
    parser.add_argument(
        "--ransac-reproj-threshold", type=float, default=5.0,
        help="Max reprojection error (pixels) for a match to count as a RANSAC inlier.",
    )
    parser.add_argument(
        "--min-good-matches", type=int, default=8,
        help="Minimum ratio-test-surviving matches required before attempting "
        "RANSAC at all; below this the similarity is 0.0.",
    )
    parser.add_argument("--target-azimuth", type=float, default=None, help="Render the stand-in target from this azimuth (deg) instead of the default view.")
    parser.add_argument("--target-elevation", type=float, default=20.0, help="Elevation (deg) for --target-azimuth.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for the search (azimuth offset + refine window). Omit for the original deterministic search.")
    parser.add_argument("--output", type=Path, default=Path("output") / "orb_sim_report.json")
    parser.add_argument(
        "--motion-plan",
        action="store_true",
        default=True,
        help="After the NBV search, connect several best viewpoints into a "
        "collision-free route and plot it on the hemisphere (default on).",
    )
    parser.add_argument(
        "--no-motion-plan", dest="motion_plan", action="store_false",
        help="Skip the motion-planning / hemisphere-route step.",
    )
    parser.add_argument(
        "--num-best-views", type=int, default=6,
        help="How many best, spread-out viewpoints to connect into a route.",
    )
    parser.add_argument(
        "--min-view-separation-deg", type=float, default=15.0,
        help="Minimum azimuth/elevation separation when picking the best views, "
        "so the route spreads across the hemisphere instead of clustering.",
    )
    parser.add_argument(
        "--route-steps", type=int, default=24,
        help="Joint-space interpolation waypoints per segment of the route.",
    )
    parser.add_argument(
        "--background-samples", type=int, default=150,
        help="Extra hemisphere points sampled (reachability only, no ORB) "
        "just to draw the background of the hemisphere plot.",
    )
    parser.add_argument(
        "--setup-pause", type=float, default=3.0,
        help="With --gui: seconds to pause after the scene (table/robot/workpiece) "
        "is built, before the search starts, so you can look at the initial setup. "
        "No effect in --headless mode.",
    )
    parser.add_argument(
        "--view-delay", type=float, default=0.0,
        help="With --gui: seconds to pause after every joint move (each candidate "
        "viewpoint during the search, each waypoint during motion planning), so you "
        "can watch it step by step instead of it snapping through instantly. "
        "0 (default) = no slow-down. Try 0.3-0.5 for a watchable pace. "
        "No effect in --headless mode.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()

    repo_root = args.repo_root or default_repo_root()
    robot_urdf = args.robot_urdf or (repo_root / "assets" / "steve_description" / "urdf" / "steve_ur5e.urdf")
    if args.workpiece_ply is not None:
        workpiece_ply = args.workpiece_ply
    else:
        gzipped = repo_root / "tasks" / "3d_models" / "obj_000020.ply.gz"
        plain = repo_root / "tasks" / "3d_models" / "obj_000020.ply"
        workpiece_ply = gzipped if gzipped.exists() else plain

    if not robot_urdf.exists():
        raise FileNotFoundError(
            f"Robot URDF not found: {robot_urdf}\n"
            "Pass --repo-root pointing at the folder containing assets/steve_description/, "
            "or --robot-urdf directly."
        )
    if not workpiece_ply.exists():
        raise FileNotFoundError(
            f"Workpiece .ply not found: {workpiece_ply}\n"
            "Pass --repo-root pointing at the folder containing tasks/3d_models/, "
            "or --workpiece-ply directly."
        )

    orb_params = OrbScoringParams(
        n_features=args.orb_features,
        ratio_thresh=args.ratio_test,
        ransac_reproj_threshold=args.ransac_reproj_threshold,
        min_good_matches=args.min_good_matches,
    )

    print("Building the PyBullet scene ...")
    sim = OrbViewpointSimulation(
        robot_urdf=robot_urdf,
        workpiece_ply=workpiece_ply,
        workpiece_unit_scale=args.workpiece_unit_scale,
        workpiece_rotation_z_deg=args.workpiece_rotation_z,
        gui=not args.headless,
        view_delay=args.view_delay,
    )

    if not args.headless and args.setup_pause > 0:
        print(
            f"Scene loaded -- table, UR5e arm, and workpiece are in view at the home "
            f"pose. Starting the search in {args.setup_pause:.0f}s ..."
        )
        time.sleep(args.setup_pause)

    try:
        object_center = sim.get_workpiece_center()
        print(f"Workpiece center (m): {object_center}")

        effective_radius = recommended_radius_m(sim.workpiece_half_diag_m, args.radius)
        if effective_radius > args.radius + 1e-9:
            print(
                f"This object's bounding size ({2 * sim.workpiece_half_diag_m:.3f} m diagonal) "
                f"doesn't fit in frame at --radius {args.radius:.2f} m; widening the "
                f"hemisphere-sampling radius to {effective_radius:.2f} m so the whole object is visible."
            )

        if args.target_image is not None:
            target_image = np.asarray(Image.open(args.target_image).convert("RGB"))
        else:
            print("No --target-image given; rendering a stand-in target from a fixed reference viewpoint ...")
            if args.target_azimuth is not None:
                target_image = build_target_image_at(sim, object_center, effective_radius, args.target_azimuth, args.target_elevation)
            else:
                target_image = build_default_target_image(sim, object_center, effective_radius)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            target_path = args.output.parent / "orb_sim_target.png"
            Image.fromarray(target_image).save(target_path)
            print(f"Saved stand-in target image to: {target_path}")

        start_time = time.monotonic()
        result = run_orb_next_best_view(
            sim, target_image, args.coarse_count, args.refine_count, effective_radius, orb_params, seed=args.seed
        )
        elapsed = time.monotonic() - start_time

        final = result["stage2_best"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        final_image_path = args.output.parent / "orb_sim_final.png"
        Image.fromarray(final.image).save(final_image_path)

        def _summary(view: EvaluatedView, evaluated: int, requested: int) -> dict:
            return {
                "candidates_sampled": requested,
                "candidates_reachable": evaluated,
                "orb_similarity": view.similarity,
                "azimuth_deg": view.candidate.azimuth_deg,
                "elevation_deg": view.candidate.elevation_deg,
                "position_xyz_m": list(view.candidate.position_xyz),
                "joint_positions_rad": list(view.joint_positions_rad),
            }

        report = {
            "seed": args.seed,
            "target_azimuth_deg": args.target_azimuth,
            "target_elevation_deg": args.target_elevation,
            "azimuth_offset_deg": result["azimuth_offset_deg"],
            "method": "ORB keypoints + Lowe's ratio test + RANSAC-verified homography, "
            "coarse->refine search, from-scratch PyBullet env",
            "orb_features": args.orb_features,
            "ratio_test_threshold": args.ratio_test,
            "ransac_reproj_threshold": args.ransac_reproj_threshold,
            "min_good_matches": args.min_good_matches,
            "object_center_xyz": list(object_center),
            "elapsed_sec": elapsed,
            "stage1_coarse_hemisphere_search": _summary(result["stage1_best"], result["stage1_evaluated"], args.coarse_count),
            "stage2_local_refinement": _summary(result["stage2_best"], result["stage2_evaluated"], args.refine_count),
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

        print(f"\nSaved final wrist-camera image to: {final_image_path}")
        print(f"Saved report to: {args.output}")
        print(
            f"\nFINAL next-best-view: azimuth={final.candidate.azimuth_deg:.1f} deg, "
            f"elevation={final.candidate.elevation_deg:.1f} deg, "
            f"orb_similarity={final.similarity:.3f} -- reached in {elapsed:.2f}s."
        )

        if args.motion_plan:
            print(
                f"\n[Motion planning] Selecting up to {args.num_best_views} best, "
                "spread-out viewpoints ..."
            )
            pool = result["stage1_all"] + result["stage2_all"]
            chosen = motion_planning.select_best_views(
                pool, args.num_best_views, args.min_view_separation_deg
            )
            route = sorted(chosen, key=lambda view: view.candidate.azimuth_deg)
            print(
                f"[Motion planning] Connecting {len(route)} viewpoints into a "
                "collision-free route (direct joint-space interpolation, with "
                "randomized detour waypoints where the direct path collides) ..."
            )
            plan = motion_planning.plan_view_sequence(sim, route, steps_per_segment=args.route_steps)

            print(f"[Motion planning] Sampling {args.background_samples} extra hemisphere points for the plot ...")
            background_candidates = sample_fibonacci_hemisphere(object_center, args.background_samples, effective_radius)
            background_samples = motion_planning.evaluate_reachability_for_visualization(
                sim, background_candidates, object_center
            )

            hemisphere_plot_path = args.output.parent / "hemisphere_route.png"
            motion_planning.visualize_hemisphere_route(
                object_center, background_samples, route, hemisphere_plot_path
            )

            motion_report = {
                "num_views_requested": args.num_best_views,
                "min_view_separation_deg": args.min_view_separation_deg,
                "route_order": "sorted by azimuth (sweeps around the hemisphere)",
                "views": [
                    {
                        "view_index": view.candidate.index,
                        "azimuth_deg": view.candidate.azimuth_deg,
                        "elevation_deg": view.candidate.elevation_deg,
                        "orb_similarity": view.similarity,
                        "position_xyz_m": list(view.candidate.position_xyz),
                        "joint_positions_rad": list(view.joint_positions_rad),
                    }
                    for view in route
                ],
                "segments": plan["segments"],
                "all_segments_collision_free": plan["all_segments_collision_free"],
                "hemisphere_plot": str(hemisphere_plot_path),
            }
            motion_report_path = args.output.parent / "motion_plan_report.json"
            with open(motion_report_path, "w", encoding="utf-8") as handle:
                json.dump(motion_report, handle, indent=2)

            sim.reset_to_home()
            print(f"Saved hemisphere + route plot to: {hemisphere_plot_path}")
            print(f"Saved motion-plan report to: {motion_report_path}")
            print(
                f"All segments collision-free: {plan['all_segments_collision_free']} "
                f"({len(route)} views, {len(plan['segments'])} segments)"
            )
    finally:
        sim.disconnect()


if __name__ == "__main__":
    main()
