"""Closed-loop real-robot triangle viewpoint search through MoveIt 2.

The target center comes from RGB-only multi-view localization. No mesh, class,
dimensions, simulator state, or known object pose is consumed. Hardware motion
is opt-in and guarded by live robot/controller checks and explicit model review.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
import queue
import threading
import signal
import select
import sys
import xml.etree.ElementTree as ET

import numpy as np

from .configuration import load_robot_configuration
from .geometry import (
    camera_pose_to_tool_pose,
    matrix_to_quaternion_xyzw,
    transform_matrix,
)
from .manifest import ordered_joint_positions, ordered_joint_velocities
from .runtime import (ActionSession, DeploymentFault, PlanningRejected, SettlingWindow,
                      StateWatchdog, file_digest, pose_matrix, require_pose_close,
                      require_recent, require_remote_control, stamp_ns, validate_trajectory_start)


def _load_localization(path: Path, expected_frame: str) -> np.ndarray:
    document = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if document.get("coordinate_frame") != expected_frame:
        raise ValueError(
            f"localization frame {document.get('coordinate_frame')!r} does not match "
            f"planning frame {expected_frame!r}"
        )
    if document.get("estimate_kind") != "visible_surface_aim_point":
        raise ValueError("localization must contain a visible_surface_aim_point")
    center = np.asarray(document.get("center_world_m"), dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("localization center_world_m must contain three finite values")
    return center


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--target-image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--name", default="real_object")
    parser.add_argument("--views", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--radius", type=float, default=0.40)
    parser.add_argument("--azimuth-offset", type=float, default=0.0)
    parser.add_argument("--max-refinement-depth", type=int, default=2)
    parser.add_argument("--similarity-threshold", type=float, default=0.90)
    parser.add_argument("--position-tolerance", type=float, default=0.005)
    parser.add_argument("--orientation-tolerance-deg", type=float, default=2.0)
    parser.add_argument("--planning-time", type=float, default=5.0)
    parser.add_argument("--velocity-scale", type=float, default=0.05)
    parser.add_argument("--acceleration-scale", type=float, default=0.05)
    parser.add_argument("--settle-seconds", type=float, default=0.5)
    parser.add_argument("--feature-max-image-size", type=int, default=448)
    parser.add_argument("--state-max-age", type=float, default=2.0)
    parser.add_argument("--mask-backend", choices=("sam", "flat"), default="sam")
    parser.add_argument("--required-scene-object", action="append", default=[],
                        help="Reviewed collision-object ID; repeat for support, target keepout, etc.")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--acknowledge-model-reviewed",
        action="store_true",
        help=(
            "Required with --execute. Confirms that the current MoveIt scene, wrist-camera "
            "collision body, table/obstacles, and generated plans were reviewed."
        ),
    )
    return parser


def _validate_arguments(args) -> None:
    if args.execute and not args.acknowledge_model_reviewed:
        raise ValueError("--execute requires --acknowledge-model-reviewed")
    if args.execute and not args.required_scene_object:
        raise ValueError("--execute requires --required-scene-object IDs for the reviewed environment")
    for name in (
        "radius",
        "position_tolerance",
        "orientation_tolerance_deg",
        "planning_time",
        "settle_seconds",
        "state_max_age",
    ):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("velocity_scale", "acceleration_scale", "similarity_threshold"):
        if not math.isfinite(getattr(args, name)) or not 0.0 < getattr(args, name) <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in (0, 1]")
    if args.max_refinement_depth < 0:
        raise ValueError("--max-refinement-depth must be non-negative")


def main(argv=None) -> None:
    parsed, ros_arguments = _argument_parser().parse_known_args(argv)
    _validate_arguments(parsed)
    try:
        import rclpy
        from action_msgs.msg import GoalStatus
        from controller_manager_msgs.srv import ListControllers
        from geometry_msgs.msg import Pose
        from moveit_msgs.action import MoveGroup, ExecuteTrajectory
        from moveit_msgs.srv import GetPlanningScene
        from moveit_msgs.msg import (
            Constraints,
            DisplayTrajectory,
            PlanningSceneComponents,
            MoveItErrorCodes,
            OrientationConstraint,
            PositionConstraint,
        )
        from neo_msgs2.msg import EmergencyStopState
        from nav_msgs.msg import Odometry
        from rcl_interfaces.srv import GetParameters
        from rosidl_runtime_py.convert import message_to_ordereddict
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
        from sensor_msgs.msg import JointState
        from shape_msgs.msg import SolidPrimitive
        from std_msgs.msg import Bool
        from std_srvs.srv import Trigger
        from ur_dashboard_msgs.msg import RobotMode, SafetyMode
        from ur_dashboard_msgs.srv import GetRobotMode, GetSafetyMode, IsProgramRunning, IsInRemoteControl
        from tf2_ros import Buffer, TransformListener
        from rclpy.time import Time
        from rclpy.signals import SignalHandlerOptions
    except ImportError as error:  # pragma: no cover - requires ROS installation
        raise SystemExit(
            f"findvp_search requires the sourced Steve ROS 2 workspace: {error}"
        ) from error

    try:
        from neo_srvs2.srv import LockPlatform
    except ImportError as error:  # plan-only remains useful on partial student builds
        if parsed.execute:
            raise SystemExit(
                "--execute requires neo_srvs2 Python interfaces; build and source neo_srvs2"
            ) from error
        LockPlatform = None

    config = load_robot_configuration(parsed.config)
    center = _load_localization(parsed.localization, config.planning_frame)
    target_image = parsed.target_image.expanduser().resolve()
    if not target_image.is_file():
        raise FileNotFoundError(f"target image not found: {target_image}")
    parsed.output_dir = parsed.output_dir.expanduser().resolve()
    parsed.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = parsed.output_dir / f"{parsed.name}_real_search.json"
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite {report_path}; choose a new --output-dir or --name")
    parsed.capture_manifest = parsed.capture_manifest.expanduser().resolve()
    localization = json.loads(parsed.localization.expanduser().read_text())
    if localization.get("target_sha256") != file_digest(target_image):
        raise ValueError("localization does not match the target image; rerun findvp_localize")
    base_reference = localization.get("base_reference")
    if not base_reference:
        raise ValueError("localization lacks base-pose provenance; collect a new survey")

    # Resolve model weights, imports and reference segmentation BEFORE any motion.
    extractor = prepared_target = mask_provider = None
    if parsed.execute:
        from sample.dinov3_feature_matching import DINOv3FeatureExtractor
        from sample.target_guided_similarity import prepare_target_image, rank_triangle_views
        extractor = DINOv3FeatureExtractor(
            max_image_size=parsed.feature_max_image_size, upscale_small_images=True)
        prepared_target = prepare_target_image(target_image, extractor=extractor)
        from .segmentation import make_mask_provider
        mask_provider = make_mask_provider(parsed.mask_backend)
        if mask_provider is not None:
            mask_provider(prepared_target.image)  # validate inference before motion

    from findvp_ros.triangle_search import (
        hemisphere_triangles,
        subdivide_spherical_triangle,
    )

    class SearchNode(Node):
        def __init__(self) -> None:
            super().__init__("findvp_search")
            self.emergency = None
            self.safety_mode = None
            self.robot_mode = None
            self.program_running = None
            self.remote_control = None
            self.joint_state = None
            self.odom = None
            self.watchdog = StateWatchdog(parsed.state_max_age)
            self.actions = ActionSession(lambda: rclpy.spin_once(self, timeout_sec=.05))
            self.dashboard_pending = {}
            self.dashboard_sent = {}
            self.controller_state = None
            self.armed = False
            self.abort_reason = None
            latched_status = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(
                EmergencyStopState,
                "/emergency_stop_state",
                lambda value: self._receive("emergency", value),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                SafetyMode,
                "/io_and_status_controller/safety_mode",
                lambda value: self._receive("safety_mode", value, heartbeat=False),
                latched_status,
            )
            self.create_subscription(
                RobotMode,
                "/io_and_status_controller/robot_mode",
                lambda value: self._receive("robot_mode", value, heartbeat=False),
                latched_status,
            )
            self.create_subscription(
                Bool,
                "/io_and_status_controller/robot_program_running",
                lambda value: self._receive("external_program", bool(value.data), heartbeat=False),
                latched_status,
            )
            self.create_subscription(
                JointState, config.joint_states_topic, self._on_joint_state,
                qos_profile_sensor_data,
            )
            self.move_group = ActionClient(self, MoveGroup, config.move_action)
            self.execute_action = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
            self.display = self.create_publisher(DisplayTrajectory, "/display_planned_path", 1)
            self.create_subscription(Odometry, config.odom_topic,
                                     lambda value: self._receive("odom", value), qos_profile_sensor_data)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.scene_client = self.create_client(GetPlanningScene, "/get_planning_scene")
            self.description_client = self.create_client(GetParameters, "/move_group/get_parameters")
            self.controller_client = self.create_client(
                ListControllers, "/controller_manager/list_controllers"
            )
            self.capture_client = self.create_client(Trigger, "/findvp/capture")
            self.lock_client = (
                self.create_client(LockPlatform, "/lock_platform")
                if LockPlatform is not None
                else None
            )
            self.dashboard = {
                "safety_mode": (self.create_client(GetSafetyMode, "/dashboard_client/get_safety_mode"), GetSafetyMode),
                "robot_mode": (self.create_client(GetRobotMode, "/dashboard_client/get_robot_mode"), GetRobotMode),
                "program_running": (self.create_client(IsProgramRunning, "/dashboard_client/program_running"), IsProgramRunning),
                "remote_control": (self.create_client(IsInRemoteControl, "/dashboard_client/is_in_remote_control"), IsInRemoteControl),
            }
            self.external_program = None
            self.create_timer(.5, self._poll_status)

        def _receive(self, name, value, heartbeat=True):
            setattr(self, name, value)
            if heartbeat:
                self.watchdog.update(name)
            if self.armed:
                unsafe = (
                    (name == "emergency" and value.emergency_state != EmergencyStopState.EMFREE)
                    or (name == "safety_mode" and value.mode != 1)
                    or (name == "robot_mode" and value.mode != 7)
                    or (name in ("program_running", "external_program", "remote_control") and value is not True)
                    or (name == "controller_state" and value != "active")
                )
                if unsafe:
                    self.abort_reason = self.abort_reason or f"unsafe {name} reported during session"

        def _poll_status(self):
            # UR mode topics can be change-only. Poll read-only dashboard services
            # for liveness instead of pretending cached mode messages are heartbeats.
            queries = dict(self.dashboard)
            queries["controller_state"] = (self.controller_client, ListControllers)
            for name, (client, service) in queries.items():
                pending = self.dashboard_pending.get(name)
                if pending is not None:
                    if not pending.done():
                        continue  # watchdog expires a hung request
                    self.dashboard_pending.pop(name)
                    try:
                        response = pending.result()
                        if time.monotonic() - self.dashboard_sent[name] > parsed.state_max_age:
                            continue  # an old service response is not a current status sample
                        if name == "controller_state":
                            state = {c.name: c.state for c in response.controller}.get(config.controller_name)
                            self._receive(name, state)
                        elif response.success:
                            self._receive(name, getattr(response, name))
                    except Exception as error:
                        self.get_logger().error(f"status query failed: {error}")
                if client.service_is_ready():
                    self.dashboard_pending[name] = client.call_async(service.Request())
                    self.dashboard_sent[name] = time.monotonic()

        def _on_joint_state(self, value) -> None:
            try:
                ordered_joint_positions(value, config.joint_names)
            except ValueError:
                return
            self._receive("joint_state", value)

        def spin_until(self, predicate, timeout: float, description: str) -> None:
            deadline = time.monotonic() + timeout
            while not predicate() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.05)
            if not predicate():
                raise RuntimeError(f"timed out waiting for {description}")

        def motion_is_safe(self) -> tuple[bool, str]:
            try:
                self.watchdog.require("emergency", "joint_state", "odom", "safety_mode",
                                      "robot_mode", "program_running", "controller_state", "remote_control")
                require_remote_control(self.remote_control)
                now = self.get_clock().now().nanoseconds
                require_recent(stamp_ns(self.joint_state), now, parsed.state_max_age, "joint state")
                self.require_base_unchanged()
            except (ValueError, RuntimeError) as error:
                return False, str(error)
            if self.emergency is None or self.safety_mode is None or self.robot_mode is None:
                return False, "robot safety/status topics are not ready"
            if int(self.emergency.emergency_state) != int(EmergencyStopState.EMFREE):
                return False, "mobile platform emergency stop is not clear"
            if int(self.safety_mode.mode) != 1:
                return False, f"UR safety mode is not NORMAL (mode={self.safety_mode.mode})"
            if int(self.robot_mode.mode) != 7:
                return False, f"UR robot mode is not RUNNING (mode={self.robot_mode.mode})"
            if self.program_running is not True:
                return False, "UR external-control program is not reported running"
            if self.external_program is not True:
                return False, "UR driver has not confirmed the external-control program is running"
            if self.controller_state != "active":
                return False, "required trajectory controller is not active"
            return True, "ready"

        def require_safe(self):
            if self.abort_reason is not None:
                raise DeploymentFault(self.abort_reason)
            if self.actions.faulted:
                raise DeploymentFault("motion session is aborted")
            safe, reason = self.motion_is_safe()
            if not safe:
                raise DeploymentFault(reason)

        def require_base_unchanged(self):
            self.watchdog.require("odom")
            require_recent(stamp_ns(self.odom), self.get_clock().now().nanoseconds,
                           parsed.state_max_age, "odometry")
            if (self.odom.header.frame_id != base_reference["frame"] or
                    self.odom.child_frame_id != base_reference["child_frame"]):
                raise DeploymentFault("odometry frames differ from survey")
            require_pose_close(pose_matrix(self.odom.pose.pose), base_reference["odom_from_base"],
                               .005, math.radians(.5), "base pose since survey")
            twist = self.odom.twist.twist
            speeds = [getattr(v, a) for v in (twist.linear, twist.angular) for a in ("x", "y", "z")]
            if not np.isfinite(speeds).all() or max(abs(v) for v in speeds) >= .005:
                raise DeploymentFault("mobile base is moving")

        def service(self, client, request, label):
            if not client.wait_for_service(timeout_sec=3.):
                raise DeploymentFault(f"{label} service unavailable")
            future = client.call_async(request)
            self.spin_until(future.done, 5., label)
            return future.result()

        def scene_snapshot(self):
            request = GetPlanningScene.Request()
            request.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY |
                                             PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
                                             PlanningSceneComponents.OCTOMAP |
                                             PlanningSceneComponents.ALLOWED_COLLISION_MATRIX |
                                             PlanningSceneComponents.TRANSFORMS)
            scene = self.service(self.scene_client, request, "planning scene").scene
            objects = {obj.id: obj for obj in scene.world.collision_objects}
            for name in parsed.required_scene_object:
                obj = objects.get(name)
                if obj is None or not (obj.primitives or obj.meshes or obj.planes):
                    raise DeploymentFault(f"required collision geometry missing: {name}")
            # Ignore transport timestamps: compare geometry, transforms and collision policy.
            def without_stamps(value):
                if isinstance(value, dict):
                    return {k: without_stamps(v) for k, v in value.items() if k != "stamp"}
                if isinstance(value, list):
                    return [without_stamps(v) for v in value]
                return value
            return without_stamps({"world": message_to_ordereddict(scene.world),
                                   "attached": [message_to_ordereddict(v) for v in scene.robot_state.attached_collision_objects],
                                   "transforms": [message_to_ordereddict(v) for v in scene.fixed_frame_transforms],
                                   "acm": message_to_ordereddict(scene.allowed_collision_matrix)})

        def preflight(self, execute: bool) -> dict:
            self.spin_until(
                lambda: self.joint_state is not None
                and self.emergency is not None
                and self.safety_mode is not None
                and self.robot_mode is not None
                and self.odom is not None,
                8.0,
                "joint and safety state",
            )
            if not self.move_group.wait_for_server(timeout_sec=5.0):
                raise RuntimeError(f"MoveGroup action unavailable: {config.move_action}")
            if not self.controller_client.wait_for_service(timeout_sec=5.0):
                raise RuntimeError("controller manager list service is unavailable")
            future = self.controller_client.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
            if not future.done() or future.exception() is not None:
                raise RuntimeError("could not inspect controller states")
            controllers = {item.name: item.state for item in future.result().controller}
            controller_state = controllers.get(config.controller_name, "missing")
            self.require_base_unchanged()
            if execute:
                try:
                    self.spin_until(lambda: self.motion_is_safe()[0], 8., "fresh, normal robot/controller status")
                except RuntimeError as error:
                    raise DeploymentFault(f"execution preflight failed: {self.motion_is_safe()[1]}") from error
                safe, reason = self.motion_is_safe()
                if not safe:
                    raise RuntimeError(reason)
                self.armed = True  # subsequent unsafe events stay latched even if they clear
                if controller_state != "active":
                    raise RuntimeError(
                        f"required controller {config.controller_name!r} is {controller_state!r}"
                    )
                if not self.capture_client.wait_for_service(timeout_sec=5.0):
                    raise RuntimeError("findvp capture service is unavailable")
                if self.lock_client is None or not self.lock_client.wait_for_service(timeout_sec=5.0):
                    raise RuntimeError("platform lock service is unavailable")
                lock_future = self.lock_client.call_async(LockPlatform.Request())
                rclpy.spin_until_future_complete(self, lock_future, timeout_sec=5.0)
                if not lock_future.done() or not lock_future.result().success:
                    raise RuntimeError("mobile platform could not be locked")
                if not self.execute_action.wait_for_server(timeout_sec=5.):
                    raise DeploymentFault("ExecuteTrajectory action unavailable")
                self.scene_snapshot()
                description_request = GetParameters.Request()
                description_request.names = ["robot_description"]
                response = self.service(self.description_client, description_request, "MoveIt robot model")
                model = ET.fromstring(response.values[0].string_value)
                camera_link = next((link for link in model.findall("link")
                                    if link.get("name") == config.camera_frame), None)
                if camera_link is None or camera_link.find("collision/geometry") is None:
                    raise DeploymentFault("calibrated camera link has no collision geometry in MoveIt's URDF")
                calibrated = self.tf_buffer.lookup_transform(config.tool_frame, config.camera_frame, Time())
                require_pose_close(pose_matrix(calibrated.transform), config.tool_from_camera,
                                   .001, math.radians(.2), "hand-eye calibration versus TF")
            return {"controller_state": controller_state, "execute": execute}

        def _goal(self, camera_viewpoint, execute: bool):
            base_from_camera = transform_matrix(
                camera_viewpoint.position_xyz, camera_viewpoint.orientation_xyzw
            )
            base_from_tool = camera_pose_to_tool_pose(
                base_from_camera, config.tool_from_camera
            )
            tool_quaternion = matrix_to_quaternion_xyzw(base_from_tool[:3, :3])

            primitive = SolidPrimitive()
            primitive.type = SolidPrimitive.SPHERE
            primitive.dimensions = [float(parsed.position_tolerance)]
            region_pose = Pose()
            region_pose.position.x, region_pose.position.y, region_pose.position.z = (
                float(value) for value in base_from_tool[:3, 3]
            )
            region_pose.orientation.w = 1.0
            position = PositionConstraint()
            position.header.frame_id = config.planning_frame
            position.link_name = config.tool_frame
            position.constraint_region.primitives = [primitive]
            position.constraint_region.primitive_poses = [region_pose]
            position.weight = 1.0

            orientation = OrientationConstraint()
            orientation.header.frame_id = config.planning_frame
            orientation.link_name = config.tool_frame
            (
                orientation.orientation.x,
                orientation.orientation.y,
                orientation.orientation.z,
                orientation.orientation.w,
            ) = tool_quaternion
            tolerance = math.radians(parsed.orientation_tolerance_deg)
            orientation.absolute_x_axis_tolerance = tolerance
            orientation.absolute_y_axis_tolerance = tolerance
            orientation.absolute_z_axis_tolerance = tolerance
            orientation.weight = 1.0

            constraints = Constraints()
            constraints.name = "findvp_camera_pose"
            constraints.position_constraints = [position]
            constraints.orientation_constraints = [orientation]
            goal = MoveGroup.Goal()
            goal.request.group_name = config.move_group
            goal.request.num_planning_attempts = 3
            goal.request.allowed_planning_time = float(parsed.planning_time)
            goal.request.max_velocity_scaling_factor = float(parsed.velocity_scale)
            goal.request.max_acceleration_scaling_factor = float(parsed.acceleration_scale)
            goal.request.goal_constraints = [constraints]
            goal.planning_options.plan_only = not execute
            goal.planning_options.look_around = False
            goal.planning_options.replan = False
            return goal

        def plan(self, viewpoint):
            self.require_base_unchanged()
            scene = self.scene_snapshot() if parsed.execute else None
            wrapped = self.actions.run(self.move_group, self._goal(viewpoint, False),
                                       parsed.planning_time + 10.,
                                       self.require_safe if parsed.execute else None)
            result = wrapped.result
            code = int(result.error_code.val)
            if code in (MoveItErrorCodes.PLANNING_FAILED, MoveItErrorCodes.NO_IK_SOLUTION,
                        MoveItErrorCodes.GOAL_IN_COLLISION, MoveItErrorCodes.GOAL_CONSTRAINTS_VIOLATED):
                raise PlanningRejected(f"no valid candidate plan: MoveIt code {code}")
            if wrapped.status != GoalStatus.STATUS_SUCCEEDED or code != MoveItErrorCodes.SUCCESS:
                raise DeploymentFault(f"planning failed: action status {wrapped.status}, MoveIt code {code}")
            trajectory = result.planned_trajectory.joint_trajectory
            if not trajectory.points:
                raise PlanningRejected("planner returned an empty trajectory")
            display = DisplayTrajectory()
            display.trajectory_start = result.trajectory_start
            display.trajectory = [result.planned_trajectory]
            self.display.publish(display)
            metadata = {
                "planning_time_s": float(result.planning_time),
                "trajectory_points": len(trajectory.points),
                "joint_names": list(trajectory.joint_names),
                "trajectory": message_to_ordereddict(result.planned_trajectory),
            }
            return result.planned_trajectory, metadata, scene

        def execute(self, trajectory, scene):
            # Remain responsive to status updates while the operator inspects RViz.
            if not sys.stdin.isatty():
                raise DeploymentFault("execution requires an interactive operator terminal")
            print("Inspect /display_planned_path in RViz. Type EXECUTE for this trajectory: ",
                  end="", flush=True)
            deadline = time.monotonic() + 120.
            answer = None
            while answer is None and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=.05)
                self.require_safe()
                if select.select([sys.stdin], [], [], 0)[0]:
                    answer = sys.stdin.readline().strip()
            if answer != "EXECUTE":
                raise DeploymentFault("operator did not approve this trajectory")
            self.require_safe()
            if self.scene_snapshot() != scene:
                raise DeploymentFault("planning scene changed after planning; refusing trajectory")
            self.require_safe()
            validate_trajectory_start(trajectory, config.joint_names,
                                      ordered_joint_positions(self.joint_state, config.joint_names))
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory  # exact displayed plan; never plan-and-execute again
            wrapped = self.actions.run(self.execute_action, goal, 120., self.require_safe)
            if (wrapped.status != GoalStatus.STATUS_SUCCEEDED or
                    wrapped.result.error_code.val != MoveItErrorCodes.SUCCESS):
                raise DeploymentFault(f"trajectory execution failed: {wrapped.result.error_code.val}")
            return {"status": "succeeded", "exact_planned_trajectory": True}

        def wait_stationary(self) -> None:
            window = SettlingWindow(parsed.settle_seconds)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.05)
                self.require_safe()
                if window.update(stamp_ns(self.joint_state),
                                 ordered_joint_velocities(self.joint_state, config.joint_names)):
                    return
            raise RuntimeError("robot did not become stationary before capture")

        def capture(self, viewpoint) -> dict:
            self.wait_stationary()
            after = self.get_clock().now().nanoseconds
            future = self.capture_client.call_async(Trigger.Request())
            deadline = time.monotonic() + 8.
            while not future.done() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=.05)
                self.require_safe()
            if not future.done() or future.exception() is not None or not future.result().success:
                raise DeploymentFault("camera capture failed or timed out")
            receipt = json.loads(future.result().message)
            if Path(receipt["manifest"]).resolve() != parsed.capture_manifest:
                raise DeploymentFault("capture service writes a different manifest")
            document = json.loads(parsed.capture_manifest.read_text(encoding="utf-8"))
            record = dict(document["observations"][int(receipt["index"])])
            if (document["coordinate_frame"] != config.planning_frame or
                    record["stamp_ns"] != receipt["stamp_ns"] or record["image"] != receipt["image"] or
                    record["stamp_ns"] <= after or record["camera_frame"] != config.camera_frame):
                raise DeploymentFault("capture receipt/pose/timestamp mismatch")
            requested = transform_matrix(viewpoint.position_xyz, viewpoint.orientation_xyzw)
            require_pose_close(record["world_from_camera"], requested, parsed.position_tolerance * 2.,
                               math.radians(parsed.orientation_tolerance_deg * 2.), "camera endpoint")
            record["image_file"] = str((parsed.capture_manifest.parent / record["image"]).resolve())
            return record

        def rank_responsively(self, operation):
            """Keep status subscriptions alive during potentially slow GPU inference."""
            result = queue.Queue()
            def worker():
                try:
                    result.put((True, operation()))
                except BaseException as error:
                    result.put((False, error))
            threading.Thread(target=worker, daemon=True).start()
            while result.empty():
                rclpy.spin_once(self, timeout_sec=.05)
                self.require_safe()
            success, value = result.get()
            if not success:
                raise value
            return value

    # Keep the ROS context alive for bounded cancellation on Ctrl+C/SIGTERM.
    rclpy.init(args=ros_arguments, signal_handler_options=SignalHandlerOptions.NO)
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt()
    old_term_handler = signal.signal(signal.SIGTERM, interrupt)
    node = SearchNode()
    report = {
        "schema_version": 1,
        "status": "in_progress",
        "mode": "execute" if parsed.execute else "plan_only",
        "coordinate_frame": config.planning_frame,
        "target_image": str(target_image),
        "localization": str(parsed.localization.expanduser().resolve()),
        "object_prior_used": False,
        "aim_point_xyz_m": center.tolist(),
        "levels": [],
        "best_observation": None,
        "base_reference": base_reference,
    }
    try:
        report["preflight"] = node.preflight(parsed.execute)
        triangles, viewpoints = hemisphere_triangles(
            tuple(center), parsed.radius, parsed.views, parsed.azimuth_offset
        )
        best_score = -math.inf
        for level in range(parsed.max_refinement_depth + 1):
            level_records = []
            level_report = {"level": level, "candidates": level_records}
            report["levels"].append(level_report)
            for triangle, viewpoint in zip(triangles, viewpoints):
                record = dict(triangle)
                record["requested_camera_pose"] = {
                    "position_xyz_m": list(viewpoint.position_xyz),
                    "orientation_xyzw": list(viewpoint.orientation_xyzw),
                }
                level_records.append(record)
                try:
                    trajectory, record["plan"], scene = node.plan(viewpoint)
                    record["planned"] = True
                    # Persist the full plan before approval or hardware execution.
                    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    if parsed.execute:
                        record["execution"] = node.execute(trajectory, scene)
                        record["observation"] = node.capture(viewpoint)
                        record["image_file"] = record["observation"]["image_file"]
                        record["captured"] = True
                except PlanningRejected as error:
                    record["planned"] = False
                    record["captured"] = False
                    record["failure"] = f"{type(error).__name__}: {error}"
                    node.get_logger().error(record["failure"])

            viewpoints_path = parsed.output_dir / f"{parsed.name}_level_{level:02d}_viewpoints.json"
            for record in level_records:
                if record.get("captured"):
                    record["image_filename"] = os.path.relpath(
                        record["image_file"], viewpoints_path.parent
                    )
            scored_records = [item for item in level_records if item.get("captured")]
            viewpoints_path.write_text(json.dumps(scored_records if parsed.execute else level_records,
                                                  indent=2) + "\n", encoding="utf-8")
            level_report["viewpoints_file"] = str(viewpoints_path)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if not parsed.execute:
                if not any(item.get("planned") for item in level_records):
                    raise DeploymentFault("no candidate has a valid plan")
                report["status"] = "plan_only_complete"
                break
            captured = [item for item in level_records if item.get("captured")]
            if not captured:
                raise RuntimeError("no candidate at this level was captured")
            ranking = node.rank_responsively(lambda: rank_triangle_views(
                target_image,
                viewpoints_path,
                extractor=extractor,
                prepared_target=prepared_target,
                target_guided_candidates=True,
                candidate_mask_provider=mask_provider,
            ))
            level_report["ranking_file"] = ranking["report_file"]
            level_report["best_score"] = float(ranking["ranking"][0]["score"])
            winner_id = int(ranking["best_triangle"])
            winner = next(item for item in triangles if int(item["triangle"]) == winner_id)
            improved = level_report["best_score"] > best_score
            if improved:
                best_score = level_report["best_score"]
                best_record = next(item for item in captured if int(item["triangle"]) == winner_id)
                report["best_observation"] = {"score": best_score, "level": level,
                                              "triangle": winner_id, **best_record["observation"]}
            report["best_score"] = best_score
            if best_score >= parsed.similarity_threshold or level >= parsed.max_refinement_depth:
                report["status"] = "complete"
                report["stop_reason"] = ("similarity_threshold" if best_score >= parsed.similarity_threshold
                                         else "refinement_budget_exhausted")
                break
            if not improved:
                report["status"] = "complete"
                report["stop_reason"] = "no_improvement"
                break
            triangles, viewpoints = subdivide_spherical_triangle(
                winner, tuple(center), parsed.radius
            )
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        node.get_logger().info(f"Search report: {report_path}")
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        try:
            node.actions.cancel()
            report["action_cleanup"] = "no_pending_action"
        except BaseException as cleanup_error:
            report["action_cleanup"] = str(cleanup_error)
            node.get_logger().fatal(str(cleanup_error))
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        if parsed.execute:
            node.get_logger().warning("Base remains locked. No automatic return motion; use the reviewed stow procedure.")
        node.destroy_node()
        rclpy.shutdown()
        signal.signal(signal.SIGTERM, old_term_handler)


if __name__ == "__main__":
    main()
