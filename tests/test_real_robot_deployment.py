import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from findvp_ros.configuration import load_robot_configuration
from findvp_ros.geometry import camera_pose_to_tool_pose, transform_matrix
from findvp_ros.image_conversion import ros_image_to_pil
from findvp_ros.manifest import (
    append_observation,
    camera_matrix_from_info,
    make_observation_record,
    ordered_joint_positions,
    ordered_joint_velocities,
)
from findvp_ros.triangle_search import hemisphere_triangles, subdivide_spherical_triangle
from findvp_ros.steve import STEVE_MOVEIT_ARGUMENTS


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_steve_moveit_launch_arguments_match_robot_configuration():
    config = load_robot_configuration(REPO_ROOT / "config" / "steve_real.yaml")
    assert STEVE_MOVEIT_ARGUMENTS["robot_type"] == "mpo_700"
    assert STEVE_MOVEIT_ARGUMENTS["arm_type"] == "ur5e"
    prefix = STEVE_MOVEIT_ARGUMENTS["prefix"]
    assert prefix == "ur5e"
    assert config.tool_frame == prefix + "tool0"
    assert all(name.startswith(prefix) for name in config.joint_names)
    for flag in ("use_sim_time", "use_gz", "use_mock_hardware"):
        assert STEVE_MOVEIT_ARGUMENTS[flag] == "False"


def test_steve_configuration_matches_live_names_and_handeye():
    config = load_robot_configuration(REPO_ROOT / "config" / "steve_real.yaml")
    assert config.planning_frame == "ur5ebase_link"
    assert config.camera_frame.endswith("_handeye")
    assert config.joint_names[0] == "ur5eshoulder_pan_joint"
    assert all("ur5e_" not in name for name in config.joint_names)
    assert np.allclose(config.tool_from_camera[:3, 3], [0.0348268212, -0.0039878706, 0.0655307955])


def test_camera_target_is_converted_to_tool_target():
    base_from_camera = transform_matrix((0.4, -0.1, 0.6), (0, 0, 0, 1))
    tool_from_camera = transform_matrix((0.03, 0, 0.06), (0, 0, 0, 1))
    result = camera_pose_to_tool_pose(base_from_camera, tool_from_camera)
    assert np.allclose(result[:3, 3], [0.37, -0.1, 0.54])
    assert np.allclose(result @ tool_from_camera, base_from_camera)


def test_joint_states_are_mapped_by_name_not_array_order():
    message = SimpleNamespace(
        name=["j3", "j1", "j2"],
        position=[3.0, 1.0, 2.0],
        velocity=[0.3, 0.1, 0.2],
    )
    assert ordered_joint_positions(message, ("j1", "j2", "j3")) == [1.0, 2.0, 3.0]
    assert ordered_joint_velocities(message, ("j1", "j2", "j3")) == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="missing"):
        ordered_joint_positions(message, ("j1", "j4"))


def test_real_observation_manifest_contains_no_object_prior(tmp_path):
    record = make_observation_record(
        image="view.png",
        label="first",
        intrinsics=np.asarray([[600, 0, 320], [0, 600, 240], [0, 0, 1]]),
        distortion_coefficients=[0, 0, 0, 0, 0],
        planning_from_camera=np.eye(4),
        stamp_ns=42,
        camera_frame="calibrated_camera",
        image_header_frame="driver_camera",
        joint_names=("a", "b"),
        joint_positions_rad=[0.1, 0.2],
    )
    path = tmp_path / "observations.json"
    assert append_observation(path, "robot_base", record) == 0
    assert append_observation(path, "robot_base", {**record, "label": "second"}) == 1
    document = json.loads(path.read_text())
    assert document["estimate_input"] == "calibrated_rgb_only"
    assert len(document["observations"]) == 2
    assert "object" not in json.dumps(document).lower()
    with pytest.raises(ValueError, match="coordinate frame"):
        append_observation(path, "map", record)


def test_camera_info_and_padded_bgr_image_conversion():
    info = SimpleNamespace(k=[600, 0, 1, 0, 610, 1, 0, 0, 1])
    assert camera_matrix_from_info(info)[1, 1] == 610
    # Two BGR pixels followed by two row-padding bytes.
    message = SimpleNamespace(
        encoding="bgr8", width=2, height=1, step=8,
        data=bytes([3, 2, 1, 30, 20, 10, 0, 0]),
    )
    image = ros_image_to_pil(message)
    assert image.mode == "RGB"
    assert list(image.getdata()) == [(1, 2, 3), (10, 20, 30)]


def test_ros_triangle_search_matches_object_agnostic_geometry():
    triangles, viewpoints = hemisphere_triangles((0.4, 0.0, 0.3), 0.4, 3, 10.0)
    assert len(triangles) == len(viewpoints) == 3
    assert all(np.isclose(np.linalg.norm(np.asarray(v.position_xyz) - [0.4, 0, 0.3]), 0.4)
               for v in viewpoints)
    children, child_views = subdivide_spherical_triangle(
        triangles[0], (0.4, 0.0, 0.3), 0.4
    )
    assert len(children) == len(child_views) == 3
    assert all(child["triangle_path"][:1] == [1] for child in children)
