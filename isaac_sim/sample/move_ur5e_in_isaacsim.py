"""
Run this from Isaac Sim's Script Editor after opening the USDA scene.

Purpose:
- move the UR5e safely through its articulation
- avoid breaking the robot by rotating links directly in the viewport

Usage:
1. Open the scene in Isaac Sim.
2. Open Window > Script Editor.
3. Load this file.
4. Edit JOINT_TARGETS_RAD below.
5. Run it.

Notes:
- joint targets are in radians
- unspecified joints stay at their current positions
- the script pauses after the move so you can inspect the pose
"""

import asyncio

import numpy as np
import omni.usd
from isaacsim.core.api.world import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
ROBOT_CANDIDATE_PATHS = (
    "/World/Robot",
    "/World/Robot/ur5e",
)
MOVE_DURATION_SEC = 3.0

# Edit these targets as needed. Values are radians.
JOINT_TARGETS_RAD = {
    "shoulder_pan_joint": 0.0,
    "shoulder_lift_joint": -1.57,
    "elbow_joint": 1.57,
    "wrist_1_joint": -1.57,
    "wrist_2_joint": -1.57,
    "wrist_3_joint": 0.0,
}

def get_robot_candidate_paths(stage):
    valid_paths = []
    for path in ROBOT_CANDIDATE_PATHS:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            valid_paths.append(path)
    return valid_paths


async def create_robot_wrapper(world, stage):
    candidate_paths = get_robot_candidate_paths(stage)
    if not candidate_paths:
        raise RuntimeError(
            "Could not find the robot prim. Expected one of: "
            + ", ".join(ROBOT_CANDIDATE_PATHS)
        )

    errors = []
    for candidate_path in candidate_paths:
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


async def move_robot():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No stage is open. Open the saved USDA scene first.")

    if World.instance():
        World.instance().clear_instance()

    world = World()
    await world.initialize_simulation_context_async()
    robot_prim_path, robot = await create_robot_wrapper(world, stage)

    dof_names = list(robot.dof_names)
    current_positions = np.array(robot.get_joint_positions(), dtype=float)
    target_positions = current_positions.copy()

    print(f"Robot prim used for articulation control: {robot_prim_path}")
    print("Detected joints:")
    for name in dof_names:
        print(f"  {name}")

    missing_joint_names = []
    for joint_name, target_value in JOINT_TARGETS_RAD.items():
        if joint_name not in dof_names:
            missing_joint_names.append(joint_name)
            continue
        joint_index = dof_names.index(joint_name)
        target_positions[joint_index] = target_value

    if missing_joint_names:
        print("Warning: these joint names were not found and were skipped:")
        for joint_name in missing_joint_names:
            print(f"  {joint_name}")

    print("Current joint positions:")
    print(current_positions)
    print("Target joint positions:")
    print(target_positions)

    await world.play_async()
    robot.apply_action(ArticulationAction(joint_positions=target_positions))
    await asyncio.sleep(MOVE_DURATION_SEC)
    world.pause()


asyncio.ensure_future(move_robot())
