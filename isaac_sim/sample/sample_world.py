import argparse
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp


parser = argparse.ArgumentParser(
    description="Tabletop UR5e scene with gripper and wrist-mounted RealSense-style camera."
)
parser.add_argument("--headless", action="store_true", help="Run without the Isaac Sim UI.")
parser.add_argument(
    "--robot-usd",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "isaacsim_5.1.0_ur5e-main" / "ur5e_2f85mm" / "ur5e.usd",
    help="Path to the UR5e robot USD to reference into the scene.",
)
parser.add_argument(
    "--save-usd",
    type=Path,
    default=None,
    help="Optional output path for exporting the composed tabletop world as a USD file.",
)
parser.add_argument(
    "--robot-base-z",
    type=float,
    default=0.75,
    help="Robot base height in meters. Default matches the tabletop surface.",
)
parser.add_argument(
    "--headless-steps",
    type=int,
    default=240,
    help="Number of simulation steps to run before exiting in headless mode.",
)
parser.add_argument(
    "--workpiece-ply",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "tasks" / "3d_models" / "obj_000020.ply",
    help="Optional ASCII PLY mesh/point-cloud to place on the table as the sample object.",
)
parser.add_argument(
    "--workpiece-unit-scale",
    type=float,
    default=0.001,
    help="Scale factor to convert the PLY units into meters. Default assumes millimeters.",
)
parser.add_argument(
    "--workpiece-rotation-z",
    type=float,
    default=0.0,
    help="Extra Z rotation for the sample object in degrees.",
)
args = parser.parse_args()

simulation_app = SimulationApp({"headless": args.headless})

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics


ROBOT_PRIM_PATH = "/World/Robot"
SCENE_PRIM_PATH = "/World/Scene"
WORKPIECE_PRIM_PATH = f"{SCENE_PRIM_PATH}/Workpiece"
ROBOT_CANDIDATE_PATHS = (
    ROBOT_PRIM_PATH,
    f"{ROBOT_PRIM_PATH}/ur5e",
)
DEFAULT_WORKPIECE_XY = (0.45, -0.10)

# Compact upright home pose. This avoids the fully stretched horizontal default pose.
INITIAL_JOINT_POSITIONS_RAD = {
    "shoulder_pan_joint": 0.0,
    "shoulder_lift_joint": -1.57,
    "elbow_joint": 1.57,
    "wrist_1_joint": -1.57,
    "wrist_2_joint": -1.57,
    "wrist_3_joint": 0.0,
}


def set_pose(prim, translation=None, rotation_xyz_deg=None, scale=None):
    xform = UsdGeom.XformCommonAPI(prim)
    if translation is not None:
        xform.SetTranslate(Gf.Vec3d(*translation))
    if rotation_xyz_deg is not None:
        xform.SetRotate(
            Gf.Vec3f(*rotation_xyz_deg),
            UsdGeom.XformCommonAPI.RotationOrderXYZ,
        )
    if scale is not None:
        xform.SetScale(Gf.Vec3f(*scale))


def define_colored_cube(stage, prim_path, size_xyz, translation_xyz, color_rgb, collision=True):
    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.CreateSizeAttr(1.0)
    set_pose(cube.GetPrim(), translation=translation_xyz, scale=size_xyz)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube.GetPrim()


def get_world_aligned_bbox(stage, prim_path):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim does not exist at {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        includedPurposes=[
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
        ],
        useExtentsHint=True,
    )
    aligned_box = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
    minimum = np.array(aligned_box.GetMin(), dtype=float)
    maximum = np.array(aligned_box.GetMax(), dtype=float)
    center = 0.5 * (minimum + maximum)
    extent = maximum - minimum
    return minimum, maximum, center, extent


def load_ascii_ply_geometry(ply_path):
    with ply_path.open("r", encoding="utf-8") as handle:
        if handle.readline().strip() != "ply":
            raise ValueError(f"Unsupported PLY header in {ply_path}")

        format_name = None
        vertex_count = 0
        face_count = 0
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"PLY header ended unexpectedly in {ply_path}")
            stripped = line.strip()
            if stripped.startswith("format "):
                format_name = stripped.split()[1]
            elif stripped.startswith("element vertex "):
                vertex_count = int(stripped.split()[2])
            elif stripped.startswith("element face "):
                face_count = int(stripped.split()[2])
            elif stripped == "end_header":
                break

        if format_name != "ascii":
            raise ValueError(f"Only ASCII PLY is supported. Found: {format_name}")

        vertices = np.empty((vertex_count, 3), dtype=np.float32)
        for index in range(vertex_count):
            values = handle.readline().split()
            if len(values) < 3:
                raise ValueError(f"Vertex {index} in {ply_path} is incomplete")
            vertices[index] = (float(values[0]), float(values[1]), float(values[2]))

        triangles = []
        for _ in range(face_count):
            values = handle.readline().split()
            if not values:
                continue
            polygon_size = int(values[0])
            polygon_indices = [int(value) for value in values[1 : 1 + polygon_size]]
            if polygon_size < 3:
                continue
            if polygon_size == 3:
                triangles.append(polygon_indices)
                continue
            for corner_index in range(1, polygon_size - 1):
                triangles.append(
                    [
                        polygon_indices[0],
                        polygon_indices[corner_index],
                        polygon_indices[corner_index + 1],
                    ]
                )

    return vertices, np.asarray(triangles, dtype=np.int32)


def add_workpiece_from_ply(stage, ply_path, translation_xyz, unit_scale, rotation_z_deg):
    vertices, triangles = load_ascii_ply_geometry(ply_path)
    vertices_m = vertices.astype(np.float32) * float(unit_scale)

    min_bound = vertices_m.min(axis=0)
    max_bound = vertices_m.max(axis=0)
    extent = max_bound - min_bound

    local_vertices = vertices_m.copy()
    local_vertices[:, 0] -= 0.5 * (min_bound[0] + max_bound[0])
    local_vertices[:, 1] -= 0.5 * (min_bound[1] + max_bound[1])
    local_vertices[:, 2] -= min_bound[2]

    workpiece_root = stage.DefinePrim(WORKPIECE_PRIM_PATH, "Xform")
    set_pose(
        workpiece_root,
        translation=translation_xyz,
        rotation_xyz_deg=(0.0, 0.0, rotation_z_deg),
    )

    if triangles.size > 0:
        mesh = UsdGeom.Mesh.Define(stage, f"{WORKPIECE_PRIM_PATH}/Visual")
        mesh.CreatePointsAttr([Gf.Vec3f(*vertex.tolist()) for vertex in local_vertices])
        mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        mesh.CreateFaceVertexIndicesAttr(triangles.reshape(-1).tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.62, 0.70, 0.78)])
    else:
        points = UsdGeom.Points.Define(stage, f"{WORKPIECE_PRIM_PATH}/Visual")
        points.CreatePointsAttr([Gf.Vec3f(*vertex.tolist()) for vertex in local_vertices])
        points.CreateWidthsAttr([0.0025] * len(local_vertices))
        points.CreateDisplayColorAttr([Gf.Vec3f(0.62, 0.70, 0.78)])

    # Use a hidden box collider for now. It is much cheaper and more stable than
    # trying to make a high-resolution mesh collider from the raw PLY.
    collider = define_colored_cube(
        stage,
        f"{WORKPIECE_PRIM_PATH}/CollisionProxy",
        size_xyz=tuple(float(value) for value in extent),
        translation_xyz=(0.0, 0.0, float(extent[2] * 0.5)),
        color_rgb=(0.0, 0.0, 0.0),
        collision=True,
    )
    UsdGeom.Imageable(collider).MakeInvisible()

    return {
        "prim_path": WORKPIECE_PRIM_PATH,
        "source": str(ply_path),
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(triangles)),
        "extent_m": [float(value) for value in extent],
        "base_height_offset_m": 0.0,
    }


def iter_descendants(root_prim):
    stack = [root_prim]
    while stack:
        prim = stack.pop()
        yield prim
        children = list(prim.GetChildren())
        children.reverse()
        stack.extend(children)


def find_wrist_attachment_prim(stage, robot_root_path):
    root_prim = stage.GetPrimAtPath(robot_root_path)
    if not root_prim.IsValid():
        raise RuntimeError(f"Robot prim does not exist at {robot_root_path}")

    exact_candidates = [
        "ur5e_wrist_3_link",
        "wrist_3_link",
        "ur5e_tool0",
        "tool0",
        "ur5e_flange",
        "flange",
    ]
    descendants = list(iter_descendants(root_prim))

    for candidate in exact_candidates:
        for prim in descendants:
            if prim.GetName() == candidate:
                return prim

    fuzzy_candidates = ["wrist_3", "tool0", "flange"]
    for candidate in fuzzy_candidates:
        for prim in descendants:
            if candidate in prim.GetName():
                return prim

    return root_prim


def find_robot_table_prim(stage, robot_root_path):
    root_prim = stage.GetPrimAtPath(robot_root_path)
    if not root_prim.IsValid():
        raise RuntimeError(f"Robot prim does not exist at {robot_root_path}")

    descendants = list(iter_descendants(root_prim))

    for exact_name in ("Willow", "willow"):
        for prim in descendants:
            if prim.GetName() == exact_name:
                return prim

    for keyword in ("willow", "table", "desk", "workbench"):
        for prim in descendants:
            if keyword in prim.GetName().lower():
                return prim

    return None


def place_workpiece_on_robot_table(stage, robot_root_path, workpiece_info):
    table_prim = find_robot_table_prim(stage, robot_root_path)
    if table_prim is None:
        return {
            "table_prim_path": None,
            "used_fallback_xy": True,
        }

    minimum, maximum, center, extent = get_world_aligned_bbox(stage, table_prim.GetPath().pathString)
    target_x, target_y = DEFAULT_WORKPIECE_XY

    xy_margin = 0.02
    x_inside = (minimum[0] + xy_margin) <= target_x <= (maximum[0] - xy_margin)
    y_inside = (minimum[1] + xy_margin) <= target_y <= (maximum[1] - xy_margin)
    used_fallback_xy = x_inside and y_inside
    if not used_fallback_xy:
        target_x = float(center[0])
        target_y = float(center[1])

    target_z = float(maximum[2] + workpiece_info["base_height_offset_m"])
    workpiece_root = stage.GetPrimAtPath(workpiece_info["prim_path"])
    set_pose(workpiece_root, translation=(target_x, target_y, target_z))

    return {
        "table_prim_path": table_prim.GetPath().pathString,
        "table_extent_m": [float(value) for value in extent],
        "table_top_z_m": float(maximum[2]),
        "used_fallback_xy": used_fallback_xy,
        "workpiece_translation_m": [target_x, target_y, target_z],
    }


def hide_builtin_wrist_sensor(robot_prim):
    for prim in iter_descendants(robot_prim):
        if prim.GetName() == "ur5_wrist_l515":
            UsdGeom.Imageable(prim).MakeInvisible()
            return prim.GetPath().pathString
    return None


def get_robot_candidate_paths(stage):
    valid_paths = []
    for path in ROBOT_CANDIDATE_PATHS:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            valid_paths.append(path)
    return valid_paths


def create_robot_wrapper(stage):
    errors = []
    for candidate_path in get_robot_candidate_paths(stage):
        robot = SingleArticulation(prim_path=candidate_path, name="ur5e_robot")
        try:
            robot.initialize()
            return candidate_path, robot
        except Exception as exc:
            errors.append(f"{candidate_path}: {exc}")

    raise RuntimeError(
        "Failed to initialize the robot articulation for setting the home pose. Tried:\n- "
        + "\n- ".join(errors)
    )


def build_lights(stage):
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(600.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    key = UsdLux.DistantLight.Define(stage, "/World/Lights/KeyLight")
    key.CreateIntensityAttr(2500.0)
    key.CreateAngleAttr(0.6)
    set_pose(key.GetPrim(), rotation_xyz_deg=(315.0, 0.0, 35.0))


def build_scene_objects(stage):
    workpiece_translation = (DEFAULT_WORKPIECE_XY[0], DEFAULT_WORKPIECE_XY[1], args.robot_base_z)

    if args.workpiece_ply is not None and args.workpiece_ply.exists():
        return add_workpiece_from_ply(
            stage,
            args.workpiece_ply.resolve(),
            translation_xyz=workpiece_translation,
            unit_scale=args.workpiece_unit_scale,
            rotation_z_deg=args.workpiece_rotation_z,
        )

    define_colored_cube(
        stage,
        WORKPIECE_PRIM_PATH,
        size_xyz=(0.06, 0.06, 0.08),
        translation_xyz=(workpiece_translation[0], workpiece_translation[1], workpiece_translation[2] + 0.04),
        color_rgb=(0.18, 0.46, 0.82),
    )
    return {
        "prim_path": WORKPIECE_PRIM_PATH,
        "source": "fallback_cube",
        "vertex_count": 0,
        "triangle_count": 0,
        "extent_m": [0.06, 0.06, 0.08],
        "base_height_offset_m": 0.04,
    }


def add_robot(stage, robot_usd_path):
    if not robot_usd_path.exists():
        raise FileNotFoundError(f"Robot USD not found: {robot_usd_path}")

    add_reference_to_stage(str(robot_usd_path), ROBOT_PRIM_PATH)
    robot_prim = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
    set_pose(robot_prim, translation=(0.0, 0.0, args.robot_base_z), rotation_xyz_deg=(0.0, 0.0, 0.0))
    hidden_sensor_path = hide_builtin_wrist_sensor(robot_prim)
    return robot_prim, hidden_sensor_path


def add_wrist_camera(stage, robot_prim_path):
    attach_prim = find_wrist_attachment_prim(stage, robot_prim_path)
    # Match the D405 URDF convention: the bottom screw frame is the mount origin,
    # while the camera link / optical center is offset inside the housing.
    d405_link_translation = (0.01085, 0.009, 0.021)

    mount_path = f"{attach_prim.GetPath()}/wrist_camera_mount"
    mount_prim = stage.DefinePrim(mount_path, "Xform")
    set_pose(mount_prim, translation=(0.0, 0.0, -0.03), rotation_xyz_deg=(0.0, 0.0, 90.0))

    body_frame_path = f"{mount_path}/realsense_d405_mount"
    body_frame = stage.DefinePrim(body_frame_path, "Xform")
    set_pose(body_frame, translation=(0.08, 0.0, 0.05), rotation_xyz_deg=(180.0, -101.46, 0.0))

    define_colored_cube(
        stage,
        f"{body_frame_path}/Body",
        size_xyz=(0.023, 0.042, 0.042),
        translation_xyz=d405_link_translation,
        color_rgb=(0.15, 0.15, 0.17),
        collision=False,
    )

    define_colored_cube(
        stage,
        f"{body_frame_path}/MountPlate",
        size_xyz=(0.055, 0.025, 0.004),
        translation_xyz=(0.0, 0.0, 0.0),
        color_rgb=(0.45, 0.45, 0.48),
        collision=False,
    )

    optical_frame_path = f"{body_frame_path}/realsense_d405_optical"
    optical_frame = stage.DefinePrim(optical_frame_path, "Xform")
    set_pose(
        optical_frame,
        translation=d405_link_translation,
        rotation_xyz_deg=(-90.0, 0.0, -90.0),
    )

    camera = UsdGeom.Camera.Define(stage, f"{optical_frame_path}/rgb_camera")
    # USD cameras look down -Z. Flip 180 deg about X to align with the ROS-style optical frame.
    set_pose(camera.GetPrim(), rotation_xyz_deg=(180.0, 0.0, 0.0))
    camera.CreateFocalLengthAttr(2.0)
    camera.CreateHorizontalApertureAttr(3.896)
    camera.CreateVerticalApertureAttr(2.453)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 3.0))

    return attach_prim.GetPath().pathString, camera.GetPath().pathString


def export_stage(stage, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output_path))


def set_initial_robot_pose(stage):
    robot_prim_path, robot = create_robot_wrapper(stage)
    dof_names = list(robot.dof_names)
    joint_positions = np.array(robot.get_joint_positions(), dtype=float)
    applied_joint_targets = {}

    for joint_name, target_value in INITIAL_JOINT_POSITIONS_RAD.items():
        if joint_name not in dof_names:
            continue
        joint_index = dof_names.index(joint_name)
        joint_positions[joint_index] = target_value
        applied_joint_targets[joint_name] = target_value

    zeros = np.zeros_like(joint_positions)
    robot.set_joints_default_state(
        positions=joint_positions,
        velocities=zeros,
        efforts=zeros,
    )
    robot.post_reset()
    robot.set_joint_positions(joint_positions)
    robot.set_joint_velocities(zeros)

    return robot_prim_path, applied_joint_targets


world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
stage = get_current_stage()
stage.DefinePrim(SCENE_PRIM_PATH, "Xform")

build_lights(stage)
workpiece_info = build_scene_objects(stage)
robot_prim, hidden_sensor_path = add_robot(stage, args.robot_usd.resolve())
workpiece_placement_info = place_workpiece_on_robot_table(stage, ROBOT_PRIM_PATH, workpiece_info)
attach_path, camera_path = add_wrist_camera(stage, ROBOT_PRIM_PATH)

world.reset()
robot_control_path, applied_home_pose = set_initial_robot_pose(stage)
world.step(render=not args.headless)

if args.save_usd is not None:
    export_stage(stage, args.save_usd.resolve())

print(f"Robot USD: {args.robot_usd.resolve()}")
print(f"Robot articulation control prim: {robot_control_path}")
if hidden_sensor_path is not None:
    print(f"Hidden built-in wrist sensor: {hidden_sensor_path}")
print(f"Camera attached under: {attach_path}")
print(f"Camera prim path: {camera_path}")
print(f"Workpiece source: {workpiece_info['source']}")
print(f"Workpiece extent (m): {workpiece_info['extent_m']}")
if workpiece_placement_info["table_prim_path"] is not None:
    print(f"Workpiece placed on robot table: {workpiece_placement_info['table_prim_path']}")
    print(f"Workpiece translation (m): {workpiece_placement_info['workpiece_translation_m']}")
else:
    print("Robot table prim not found. Workpiece kept at fallback placement.")
if workpiece_info["triangle_count"] > 0:
    print(
        "Workpiece mesh stats: "
        f"{workpiece_info['vertex_count']} vertices, {workpiece_info['triangle_count']} triangles"
    )
print(f"Applied home pose joints: {sorted(applied_home_pose.keys())}")
if args.save_usd is not None:
    print(f"Exported stage to: {args.save_usd.resolve()}")

frame_count = 0
while simulation_app.is_running():
    world.step(render=True)
    frame_count += 1
    if args.headless and frame_count >= args.headless_steps:
        break

simulation_app.close()
