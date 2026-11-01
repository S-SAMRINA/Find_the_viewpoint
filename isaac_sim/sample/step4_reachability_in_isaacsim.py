"""
Run this from Isaac Sim's Script Editor after opening the USDA scene.

Purpose:
- sample wrist-camera viewpoints around the target object
- convert those camera poses into UR5e end-effector targets
- try IK filtering for Step 4 / Level 6 reachability
- export a JSON report that can be reused later for path planning

Current scope:
- This script is safe to run even if Lula is not configured for the UR5e.
- If Isaac Sim cannot find a valid Lula robot descriptor for this robot, the
  script still exports candidate camera / end-effector poses and prints a
  precise diagnostic about the missing config.
- If IK works, you can optionally apply the first reachable IK solution for
  inspection. That motion is IK-only, not collision planned.

Usage:
1. Open the exported USDA scene in Isaac Sim.
2. Open Window > Script Editor.
3. Load this file.
4. Adjust the constants below if needed.
5. Run it.
"""

import asyncio
import json
import math
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.api.world import World
from isaacsim.core.prims import SingleArticulation
from pxr import Gf, Usd, UsdGeom


WORKSPACE_ROOT = Path("/workspace")
OUTPUT_REPORT_PATH = WORKSPACE_ROOT / "output" / "step4_reachability_report.json"

TARGET_PRIM_PATH = "/World/Scene/Workpiece"
CAMERA_PRIM_PATH = None

ROBOT_CANDIDATE_PATHS = (
    "/World/Robot",
    "/World/Robot/ur5e",
)
EE_FRAME_CANDIDATES = (
    "ur5e_tool0",
    "tool0",
    "ur5e_flange",
    "flange",
    "ur5e_wrist_3_link",
    "wrist_3_link",
)
SUPPORTED_ROBOT_NAME_CANDIDATES = (
    "UR5e",
    "UR5E",
    "ur5e",
)

# Optional manual Lula config override. Leave as None unless you have generated
# the missing UR5e robot descriptor and planner config files.
MANUAL_URDF_PATH = None
MANUAL_ROBOT_DESCRIPTOR_PATH = None

AZIMUTHS_DEG = tuple(range(-120, 121, 30))
ELEVATIONS_DEG = (20.0, 35.0, 50.0)
ROLLS_DEG = (0.0,)
RADIUS_OFFSETS_M = (0.0, 0.10)

AUTO_APPLY_FIRST_REACHABLE_IK = False
IK_PREVIEW_HOLD_SEC = 4.0


def iter_descendants(root_prim):
    stack = [root_prim]
    while stack:
        prim = stack.pop()
        yield prim
        children = list(prim.GetChildren())
        children.reverse()
        stack.extend(children)


def get_robot_candidate_paths(stage):
    valid_paths = []
    for path in ROBOT_CANDIDATE_PATHS:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            valid_paths.append(path)
    return valid_paths


def find_named_descendant(root_prim, exact_names, fuzzy_names=()):
    descendants = list(iter_descendants(root_prim))
    for candidate in exact_names:
        for prim in descendants:
            if prim.GetName() == candidate:
                return prim

    for candidate in fuzzy_names:
        for prim in descendants:
            if candidate in prim.GetName():
                return prim

    return None


def find_end_effector_prim(stage, robot_root_path):
    root_prim = stage.GetPrimAtPath(robot_root_path)
    if not root_prim.IsValid():
        raise RuntimeError(f"Robot prim does not exist at {robot_root_path}")

    ee_prim = find_named_descendant(
        root_prim,
        exact_names=EE_FRAME_CANDIDATES,
        fuzzy_names=("tool0", "flange", "wrist_3"),
    )
    if ee_prim is None:
        raise RuntimeError(
            "Could not find a usable end-effector prim under the robot. "
            f"Expected one of: {', '.join(EE_FRAME_CANDIDATES)}"
        )
    return ee_prim


def find_camera_paths(stage):
    camera_paths = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            camera_paths.append(prim.GetPath().pathString)
    return camera_paths


def choose_camera(camera_paths, requested_path=None):
    if requested_path:
        if requested_path in camera_paths:
            return requested_path
        raise RuntimeError(
            f"Requested camera prim was not found: {requested_path}\n"
            f"Available cameras:\n- " + "\n- ".join(camera_paths)
        )

    ranked_keywords = (
        "rgb_camera",
        "realsense",
        "d405",
        "wrist_camera_mount",
        "optical",
    )
    penalty_keywords = (
        "depth",
        "infra",
        "l515",
        "color_camera",
    )

    def score(path):
        lowered = path.lower()
        total = 0
        for index, keyword in enumerate(ranked_keywords):
            if keyword in lowered:
                total += 100 - index * 10
        for keyword in penalty_keywords:
            if keyword in lowered:
                total -= 80
        return total

    sorted_paths = sorted(camera_paths, key=score, reverse=True)
    return sorted_paths[0] if sorted_paths else None


def make_transform(rotation_matrix, translation):
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = translation
    return transform


def invert_transform(transform):
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=float)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def quat_wxyz_to_matrix(quat_wxyz):
    w, x, y, z = quat_wxyz
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0:
        return np.eye(3, dtype=float)
    w, x, y, z = (w / norm, x / norm, y / norm, z / norm)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat_wxyz(rotation):
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale

    quat = np.array([w, x, y, z], dtype=float)
    quat /= np.linalg.norm(quat)
    return quat


def rotation_about_local_z(angle_rad):
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def normalize(vector):
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("Zero-length vector cannot be normalized.")
    return vector / norm


def get_prim_world_transform(prim):
    world_matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    transform = Gf.Transform(world_matrix)
    translation = np.array(transform.GetTranslation(), dtype=float)
    quat = transform.GetRotation().GetQuat()
    rotation = quat_wxyz_to_matrix(
        np.array(
            [
                float(quat.GetReal()),
                float(quat.GetImaginary()[0]),
                float(quat.GetImaginary()[1]),
                float(quat.GetImaginary()[2]),
            ],
            dtype=float,
        )
    )
    return make_transform(rotation, translation)


def get_prim_world_bbox(stage, prim_path):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Target prim was not found: {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        includedPurposes=[
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
        ],
        useExtentsHint=True,
    )
    world_bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
    minimum = np.array(world_bbox.GetMin(), dtype=float)
    maximum = np.array(world_bbox.GetMax(), dtype=float)
    center = 0.5 * (minimum + maximum)
    extent = maximum - minimum
    return center, extent


def build_look_at_camera_transform(position, target, roll_deg):
    forward = normalize(target - position)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(forward, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=float)

    right = normalize(np.cross(forward, world_up))
    up = normalize(np.cross(right, forward))

    rotation = np.column_stack((right, up, -forward))
    if abs(roll_deg) > 1e-6:
        rotation = rotation @ rotation_about_local_z(math.radians(roll_deg))

    return make_transform(rotation, position)


def sample_viewpoints(object_center, object_extent):
    base_radius = max(
        0.35,
        3.0 * float(max(object_extent[0], object_extent[1])),
        2.0 * float(object_extent[2]),
    )

    candidates = []
    index = 0
    for radius_offset in RADIUS_OFFSETS_M:
        radius = base_radius + radius_offset
        for elevation_deg in ELEVATIONS_DEG:
            elevation_rad = math.radians(elevation_deg)
            cos_elevation = math.cos(elevation_rad)
            sin_elevation = math.sin(elevation_rad)
            for azimuth_deg in AZIMUTHS_DEG:
                azimuth_rad = math.radians(azimuth_deg)
                position = object_center + np.array(
                    [
                        radius * cos_elevation * math.cos(azimuth_rad),
                        radius * cos_elevation * math.sin(azimuth_rad),
                        radius * sin_elevation,
                    ],
                    dtype=float,
                )
                for roll_deg in ROLLS_DEG:
                    candidates.append(
                        {
                            "index": index,
                            "radius_m": float(radius),
                            "azimuth_deg": float(azimuth_deg),
                            "elevation_deg": float(elevation_deg),
                            "roll_deg": float(roll_deg),
                            "camera_transform": build_look_at_camera_transform(position, object_center, roll_deg),
                        }
                    )
                    index += 1
    return candidates


def choose_solver_frame(preferred_prim_name, available_frame_names):
    exact_candidates = (
        preferred_prim_name,
        *EE_FRAME_CANDIDATES,
    )
    for candidate in exact_candidates:
        if candidate in available_frame_names:
            return candidate

    lowered = {name.lower(): name for name in available_frame_names}
    for candidate in exact_candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]

    for candidate in ("tool0", "flange", "wrist_3"):
        for frame_name in available_frame_names:
            if candidate in frame_name.lower():
                return frame_name

    raise RuntimeError(
        "Loaded Lula kinematics config does not expose a usable end-effector frame. "
        f"Available frames: {sorted(available_frame_names)}"
    )


async def create_robot_wrapper(world, stage):
    candidate_paths = get_robot_candidate_paths(stage)
    if not candidate_paths:
        raise RuntimeError(
            "Could not find the robot prim. Expected one of: "
            + ", ".join(ROBOT_CANDIDATE_PATHS)
        )

    errors = []
    for candidate_path in candidate_paths:
        # Match the articulation wrapper that already works in the move helper.
        # The kinematics solver expects an initialized articulation object with
        # the higher-level handles exposed by SingleArticulation.
        robot = SingleArticulation(prim_path=candidate_path, name="ur5e_robot")
        await world.reset_async()
        try:
            robot.initialize()
            return candidate_path, robot
        except Exception as exc:
            errors.append(f"{candidate_path}: {exc}")

    raise RuntimeError(
        "Failed to initialize the robot articulation. Tried:\n- "
        + "\n- ".join(errors)
    )


class LulaIkContext:
    def __init__(self, stage, robot_prim_path, robot, articulation_solver, kinematics_solver, source_label, ee_frame_name):
        self.stage = stage
        self.robot_prim_path = robot_prim_path
        self.robot = robot
        self.articulation_solver = articulation_solver
        self.kinematics_solver = kinematics_solver
        self.source_label = source_label
        self.ee_frame_name = ee_frame_name

    def sync_robot_base_pose(self):
        robot_prim = self.stage.GetPrimAtPath(self.robot_prim_path)
        if not robot_prim.IsValid():
            raise RuntimeError(f"Robot prim became invalid: {self.robot_prim_path}")

        robot_transform = get_prim_world_transform(robot_prim)
        base_translation = robot_transform[:3, 3]
        base_orientation = matrix_to_quat_wxyz(robot_transform[:3, :3])
        self.kinematics_solver.set_robot_base_pose(base_translation, base_orientation)

    def solve(self, target_position, target_orientation_wxyz):
        self.sync_robot_base_pose()
        return self.articulation_solver.compute_inverse_kinematics(
            target_position,
            target_orientation_wxyz,
        )


def try_create_lula_ik_context(stage, robot_prim_path, robot, ee_prim_name):
    diagnostics = []

    try:
        from isaacsim.robot_motion.motion_generation import (
            ArticulationKinematicsSolver,
            LulaKinematicsSolver,
            interface_config_loader,
        )
    except Exception as exc:
        diagnostics.append(
            "Isaac Sim motion generation imports failed, so IK is unavailable in this session: "
            f"{exc}"
        )
        return None, diagnostics

    try:
        supported_robot_names = list(interface_config_loader.get_supported_robots_with_lula_kinematics())
    except Exception as exc:
        supported_robot_names = []
        diagnostics.append(f"Could not query built-in Lula robot configs: {exc}")

    for preferred_name in SUPPORTED_ROBOT_NAME_CANDIDATES:
        matched_name = next(
            (name for name in supported_robot_names if name.lower() == preferred_name.lower()),
            None,
        )
        if matched_name is None:
            continue

        try:
            config = interface_config_loader.load_supported_lula_kinematics_solver_config(matched_name)
            kinematics_solver = LulaKinematicsSolver(**config)
            ee_frame_name = choose_solver_frame(
                ee_prim_name,
                set(kinematics_solver.get_all_frame_names()),
            )
            articulation_solver = ArticulationKinematicsSolver(robot, kinematics_solver, ee_frame_name)
            diagnostics.append(f"Using built-in Isaac Sim Lula config for robot '{matched_name}'.")
            diagnostics.append(f"Using end-effector frame '{ee_frame_name}' for IK.")
            return LulaIkContext(
                stage,
                robot_prim_path,
                robot,
                articulation_solver,
                kinematics_solver,
                source_label=f"built-in:{matched_name}",
                ee_frame_name=ee_frame_name,
            ), diagnostics
        except Exception as exc:
            diagnostics.append(f"Built-in Lula config '{matched_name}' failed to initialize: {exc}")

    manual_urdf_path = Path(MANUAL_URDF_PATH) if MANUAL_URDF_PATH else None
    manual_descriptor_path = Path(MANUAL_ROBOT_DESCRIPTOR_PATH) if MANUAL_ROBOT_DESCRIPTOR_PATH else None
    if manual_urdf_path and manual_descriptor_path:
        if manual_urdf_path.exists() and manual_descriptor_path.exists():
            try:
                kinematics_solver = LulaKinematicsSolver(
                    robot_description_path=str(manual_descriptor_path),
                    urdf_path=str(manual_urdf_path),
                )
                ee_frame_name = choose_solver_frame(
                    ee_prim_name,
                    set(kinematics_solver.get_all_frame_names()),
                )
                articulation_solver = ArticulationKinematicsSolver(robot, kinematics_solver, ee_frame_name)
                diagnostics.append(
                    "Using manual Lula config paths from MANUAL_URDF_PATH / MANUAL_ROBOT_DESCRIPTOR_PATH."
                )
                diagnostics.append(f"Using end-effector frame '{ee_frame_name}' for IK.")
                return LulaIkContext(
                    stage,
                    robot_prim_path,
                    robot,
                    articulation_solver,
                    kinematics_solver,
                    source_label="manual",
                    ee_frame_name=ee_frame_name,
                ), diagnostics
            except Exception as exc:
                diagnostics.append(f"Manual Lula config failed to initialize: {exc}")
        else:
            diagnostics.append(
                "Manual Lula config paths were set, but at least one file does not exist."
            )

    repo_urdf = WORKSPACE_ROOT / "isaacsim_5.1.0_ur5e-main" / "steve_description" / "urdf" / "steve_ur5e.urdf"
    if repo_urdf.exists():
        diagnostics.append(f"URDF found in repo: {repo_urdf}")
    diagnostics.append(
        "No usable Lula robot descriptor was found for the UR5e. "
        "Generate a Lula robot descriptor or XRDF in Isaac Sim's Robot Description Editor, "
        "then set MANUAL_URDF_PATH and MANUAL_ROBOT_DESCRIPTOR_PATH at the top of this file."
    )
    return None, diagnostics


def save_report(report):
    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


async def maybe_apply_first_reachable_ik(world, robot, reachable_candidate):
    if reachable_candidate is None or not AUTO_APPLY_FIRST_REACHABLE_IK:
        return

    print(
        "\nApplying first reachable IK solution for preview only. "
        "This is not collision planned."
    )
    await world.play_async()
    robot.apply_action(reachable_candidate["ik_action"])
    await asyncio.sleep(IK_PREVIEW_HOLD_SEC)
    world.pause()


async def main():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No stage is open. Open the saved USDA scene first.")

    if World.instance():
        World.instance().clear_instance()

    world = World()
    await world.initialize_simulation_context_async()

    robot_prim_path, robot = await create_robot_wrapper(world, stage)
    ee_prim = find_end_effector_prim(stage, robot_prim_path)

    camera_paths = find_camera_paths(stage)
    if not camera_paths:
        raise RuntimeError("No camera prims were found in the open stage.")
    camera_path = choose_camera(camera_paths, CAMERA_PRIM_PATH)
    camera_prim = stage.GetPrimAtPath(camera_path)

    object_center, object_extent = get_prim_world_bbox(stage, TARGET_PRIM_PATH)
    current_camera_transform = get_prim_world_transform(camera_prim)
    current_ee_transform = get_prim_world_transform(ee_prim)
    ee_to_camera = invert_transform(current_ee_transform) @ current_camera_transform
    camera_to_ee = invert_transform(ee_to_camera)

    print(f"Robot articulation prim: {robot_prim_path}")
    print(f"End-effector prim used for transforms: {ee_prim.GetPath()}")
    print(f"Camera prim used for sampling: {camera_path}")
    print(f"Target prim: {TARGET_PRIM_PATH}")
    print(f"Target center (m): {np.round(object_center, 4).tolist()}")
    print(f"Target extent (m): {np.round(object_extent, 4).tolist()}")

    ik_context, diagnostics = try_create_lula_ik_context(stage, robot_prim_path, robot, ee_prim.GetName())
    for line in diagnostics:
        print(line)

    candidates = sample_viewpoints(object_center, object_extent)
    print(f"Sampled {len(candidates)} candidate wrist-camera viewpoints.")

    report = {
        "robot_prim_path": robot_prim_path,
        "end_effector_prim_path": ee_prim.GetPath().pathString,
        "camera_prim_path": camera_path,
        "target_prim_path": TARGET_PRIM_PATH,
        "target_center_m": object_center.tolist(),
        "target_extent_m": object_extent.tolist(),
        "ik_source": ik_context.source_label if ik_context else None,
        "ik_end_effector_frame": ik_context.ee_frame_name if ik_context else None,
        "diagnostics": diagnostics,
        "candidates": [],
    }

    first_reachable_candidate = None
    for candidate in candidates:
        desired_camera_transform = candidate["camera_transform"]
        desired_ee_transform = desired_camera_transform @ camera_to_ee
        desired_ee_position = desired_ee_transform[:3, 3]
        desired_ee_quat = matrix_to_quat_wxyz(desired_ee_transform[:3, :3])

        candidate_report = {
            "index": candidate["index"],
            "radius_m": candidate["radius_m"],
            "azimuth_deg": candidate["azimuth_deg"],
            "elevation_deg": candidate["elevation_deg"],
            "roll_deg": candidate["roll_deg"],
            "camera_position_m": desired_camera_transform[:3, 3].tolist(),
            "camera_orientation_wxyz": matrix_to_quat_wxyz(desired_camera_transform[:3, :3]).tolist(),
            "ee_position_m": desired_ee_position.tolist(),
            "ee_orientation_wxyz": desired_ee_quat.tolist(),
            "ik_success": None,
        }

        if ik_context is not None:
            action, success = ik_context.solve(desired_ee_position, desired_ee_quat)
            candidate_report["ik_success"] = bool(success)
            if success:
                if action.joint_positions is not None:
                    candidate_report["goal_joint_positions"] = np.asarray(action.joint_positions, dtype=float).tolist()
                if first_reachable_candidate is None:
                    first_reachable_candidate = {
                        "index": candidate["index"],
                        "ik_action": action,
                    }

        report["candidates"].append(candidate_report)

    reachable_count = sum(1 for candidate in report["candidates"] if candidate["ik_success"])
    report["reachable_count"] = reachable_count
    report["candidate_count"] = len(report["candidates"])

    save_report(report)

    print(f"Reachable candidates: {reachable_count} / {len(report['candidates'])}")
    print(f"Saved Step 4 reachability report to: {OUTPUT_REPORT_PATH}")
    if not reachable_count:
        print("No reachable candidates were found with the current IK setup.")

    await maybe_apply_first_reachable_ik(world, robot, first_reachable_candidate)


asyncio.ensure_future(main())
