"""
Run this from Isaac Sim's Script Editor after opening the USDA scene.

Purpose:
- provide simple manual control of each UR5e joint
- keep the manipulator articulated while you move it live

Usage:
1. Open the scene in Isaac Sim.
2. Open Window > Script Editor.
3. Load this file.
4. Click Run.
5. Use the sliders in the "UR5e Joint Teleop" window.

Notes:
- all controlled UR5e arm joint values are in radians
- the window syncs to the robot's current pose on startup
- rerunning the script replaces the previous teleop window
"""

import asyncio
import builtins

import numpy as np
import omni.ui as ui
import omni.usd
from isaacsim.core.api.world import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction

ROBOT_CANDIDATE_PATHS = (
    "/World/Robot",
    "/World/Robot/ur5e",
)
WINDOW_TITLE = "UR5e Joint Teleop"
ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Conservative manual limits that work for the common UR5e joints in this repo.
DEFAULT_JOINT_LIMITS_RAD = {
    "shoulder_pan_joint": (-6.28, 6.28),
    "shoulder_lift_joint": (-6.28, 6.28),
    "elbow_joint": (-3.14, 3.14),
    "wrist_1_joint": (-6.28, 6.28),
    "wrist_2_joint": (-6.28, 6.28),
    "wrist_3_joint": (-6.28, 6.28),
}
HOME_JOINTS_RAD = {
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


class JointTeleopWindow:
    def __init__(self):
        self._world = None
        self._robot = None
        self._robot_prim_path = None
        self._dof_names = []
        self._controlled_joint_names = []
        self._models = {}
        self._window = None
        self._suspend_callbacks = False

    async def initialize(self):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("No stage is open. Open the saved USDA scene first.")

        if World.instance():
            World.instance().clear_instance()

        self._world = World()
        await self._world.initialize_simulation_context_async()
        self._robot_prim_path, self._robot = await create_robot_wrapper(self._world, stage)
        self._dof_names = list(self._robot.dof_names)
        self._controlled_joint_names = [
            joint_name for joint_name in ARM_JOINT_NAMES if joint_name in self._dof_names
        ]
        if not self._controlled_joint_names:
            self._controlled_joint_names = list(self._dof_names)

        await self._world.play_async()
        self._build_window()
        self.sync_from_robot()
        print(f"{WINDOW_TITLE}: controlling articulation at {self._robot_prim_path}")

    def _build_window(self):
        self._window = ui.Window(WINDOW_TITLE, width=520, height=420)
        with self._window.frame:
            with ui.VStack(spacing=8):
                ui.Label(
                    f"Robot prim: {self._robot_prim_path}\nMove sliders to send live joint targets.",
                    height=36,
                )
                with ui.HStack(height=28, spacing=6):
                    ui.Button("Sync From Robot", clicked_fn=self.sync_from_robot)
                    ui.Button("Home Pose", clicked_fn=self.set_home_pose)
                    ui.Button("Print Pose", clicked_fn=self.print_pose)
                    ui.Button("Close", clicked_fn=self.shutdown)

                ui.Spacer(height=4)
                for joint_name in self._controlled_joint_names:
                    self._build_joint_row(joint_name)

    def _build_joint_row(self, joint_name):
        min_limit, max_limit = DEFAULT_JOINT_LIMITS_RAD.get(joint_name, (-6.28, 6.28))
        with ui.HStack(height=26, spacing=8):
            ui.Label(joint_name, width=170)
            slider = ui.FloatSlider(min=min_limit, max=max_limit)
            field = ui.FloatField(width=80)
            field.model = slider.model
            slider.model.add_value_changed_fn(self._make_joint_callback())
            self._models[joint_name] = slider.model

    def _make_joint_callback(self):
        def _callback(_model):
            if self._suspend_callbacks:
                return
            self.apply_current_targets()

        return _callback

    def _get_slider_targets(self):
        target_positions = np.array(self._robot.get_joint_positions(), dtype=float)
        for joint_name in self._controlled_joint_names:
            joint_index = self._dof_names.index(joint_name)
            target_positions[joint_index] = self._models[joint_name].get_value_as_float()
        return target_positions

    def apply_current_targets(self):
        if self._robot is None:
            return
        self._robot.apply_action(ArticulationAction(joint_positions=self._get_slider_targets()))

    def _set_targets(self, joint_positions):
        self._suspend_callbacks = True
        try:
            for joint_name in self._controlled_joint_names:
                joint_index = self._dof_names.index(joint_name)
                self._models[joint_name].set_value(float(joint_positions[joint_index]))
        finally:
            self._suspend_callbacks = False
        self.apply_current_targets()

    def sync_from_robot(self):
        if self._robot is None:
            return
        current_positions = np.array(self._robot.get_joint_positions(), dtype=float)
        self._set_targets(current_positions)
        print(f"{WINDOW_TITLE}: synced sliders from robot pose")

    def set_home_pose(self):
        if self._robot is None:
            return
        target_positions = np.array(self._robot.get_joint_positions(), dtype=float)
        for joint_name, target_value in HOME_JOINTS_RAD.items():
            if joint_name in self._dof_names:
                joint_index = self._dof_names.index(joint_name)
                target_positions[joint_index] = target_value
        self._set_targets(target_positions)
        print(f"{WINDOW_TITLE}: moved robot to home pose")

    def print_pose(self):
        if self._robot is None:
            return
        positions = np.array(self._robot.get_joint_positions(), dtype=float)
        pose_by_joint = {
            joint_name: float(np.round(positions[index], 4))
            for index, joint_name in enumerate(self._dof_names)
            if joint_name in self._controlled_joint_names
        }
        print("Current joint pose:", pose_by_joint)

    def shutdown(self):
        if self._window is not None:
            self._window.visible = False
            self._window = None
        if getattr(builtins, "_ur5e_joint_teleop", None) is self:
            delattr(builtins, "_ur5e_joint_teleop")
        print(f"{WINDOW_TITLE}: closed")


previous_teleop = getattr(builtins, "_ur5e_joint_teleop", None)
if previous_teleop is not None:
    previous_teleop.shutdown()

builtins._ur5e_joint_teleop = JointTeleopWindow()
asyncio.ensure_future(builtins._ur5e_joint_teleop.initialize())
