"""Unit tests for the pure-math helpers in clip_sim.py (transforms,
quaternion<->matrix conversion, look-at rotations, hemisphere sampling).

clip_sim.py needs pybullet/torch/PIL importable just to be imported (it uses
pybullet's own quaternion<->matrix helper and its own PyBullet connection --
neither is exercised by these tests). On a machine that has the real
pybullet/torch/PIL installed (e.g. the one this project actually runs on),
those are used as-is. On a machine that doesn't (e.g. a plain CI box), this
file installs small stand-in modules first so clip_sim.py can still be
imported and its math helpers tested in isolation -- the stand-in
`getMatrixFromQuaternion` implements the same textbook quaternion-to-matrix
formula pybullet itself implements, which is exactly what lets
`test_matrix_to_quat_round_trip` catch a real bug in
`matrix_to_quat_xyzw` if one is ever introduced.

Run with:
    python -m pytest tests/test_math_helpers.py -v
or, with no pytest installed:
    python tests/test_math_helpers.py
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sample"))


def _install_stub_if_missing(module_name: str, build_stub) -> None:
    try:
        __import__(module_name)
    except ImportError:
        sys.modules[module_name] = build_stub()


def _build_stub_pybullet() -> types.ModuleType:
    module = types.ModuleType("pybullet")

    def get_matrix_from_quaternion(quaternion_xyzw):
        # Standard quaternion -> 3x3 rotation matrix (row-major, flat),
        # the same public formula pybullet's own C++ implementation uses.
        x, y, z, w = quaternion_xyzw
        return [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
            2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y),
        ]

    module.getMatrixFromQuaternion = get_matrix_from_quaternion
    module.__getattr__ = lambda name: 0  # permissive: anything else these tests don't use
    return module


def _build_stub_plain(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__getattr__ = lambda attr: 0
    return module


def _build_stub_pil() -> types.ModuleType:
    pil_package = types.ModuleType("PIL")
    image_module = types.ModuleType("PIL.Image")
    image_module.__getattr__ = lambda attr: (lambda *a, **k: None)
    pil_package.Image = image_module
    sys.modules["PIL.Image"] = image_module
    return pil_package


_install_stub_if_missing("pybullet", _build_stub_pybullet)
_install_stub_if_missing("pybullet_data", lambda: _build_stub_plain("pybullet_data"))
_install_stub_if_missing("torch", lambda: _build_stub_plain("torch"))
_install_stub_if_missing("PIL", _build_stub_pil)

import clip_sim  # noqa: E402  (import must follow the stub installation above)


# ---------------------------------------------------------------------------
# compose_transform / make_transform
# ---------------------------------------------------------------------------


def test_compose_transform_identity_at_zero():
    transform = clip_sim.compose_transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert np.allclose(transform, np.eye(4))


def test_compose_transform_translation_only():
    transform = clip_sim.compose_transform((1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    assert np.allclose(transform[:3, 3], [1.0, 2.0, 3.0])
    assert np.allclose(transform[:3, :3], np.eye(3))


def test_compose_transform_90deg_yaw_rotates_x_onto_y():
    transform = clip_sim.compose_transform((0.0, 0.0, 0.0), (0.0, 0.0, 90.0))
    rotated_x_axis = transform[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(rotated_x_axis, [0.0, 1.0, 0.0], atol=1e-9)


def test_make_transform_matches_compose_transform_for_simple_rotation():
    # compose_transform (Euler-based) and make_transform (quaternion-based,
    # via the *real or stub* pybullet quaternion->matrix conversion) should
    # agree on a plain 90 deg yaw around a translated origin.
    composed = clip_sim.compose_transform((0.5, -0.25, 0.1), (0.0, 0.0, 90.0))
    quat = (0.0, 0.0, math.sin(math.radians(45.0)), math.cos(math.radians(45.0)))
    made = clip_sim.make_transform((0.5, -0.25, 0.1), quat)
    assert np.allclose(composed, made, atol=1e-9)


# ---------------------------------------------------------------------------
# matrix_to_quat_xyzw -- round-trip through the (stub or real) pybullet
# quaternion->matrix conversion, across all four branches of Shepperd's
# method (large trace, and each of the three "largest diagonal" cases).
# ---------------------------------------------------------------------------


def _rotation_matrix_from_axis_angle(axis, angle_deg: float) -> np.ndarray:
    axis = clip_sim.normalize(np.asarray(axis, dtype=float))
    angle = math.radians(angle_deg)
    x, y, z = axis
    c, s, C = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ]
    )


def _assert_quat_round_trips_to_same_rotation(rotation: np.ndarray) -> None:
    quat_xyzw = clip_sim.matrix_to_quat_xyzw(rotation)
    x, y, z, w = quat_xyzw
    assert math.isclose(x * x + y * y + z * z + w * w, 1.0, abs_tol=1e-6)
    rebuilt_flat = clip_sim.p.getMatrixFromQuaternion(quat_xyzw)
    rebuilt = np.asarray(rebuilt_flat, dtype=float).reshape(3, 3)
    assert np.allclose(rebuilt, rotation, atol=1e-6)


def test_matrix_to_quat_round_trip_identity():
    _assert_quat_round_trips_to_same_rotation(np.eye(3))


def test_matrix_to_quat_round_trip_small_angle_takes_large_trace_branch():
    _assert_quat_round_trips_to_same_rotation(_rotation_matrix_from_axis_angle((0.0, 0.0, 1.0), 10.0))


def test_matrix_to_quat_round_trip_180deg_about_x_takes_xx_largest_branch():
    _assert_quat_round_trips_to_same_rotation(_rotation_matrix_from_axis_angle((1.0, 0.0, 0.0), 179.0))


def test_matrix_to_quat_round_trip_180deg_about_y_takes_yy_largest_branch():
    _assert_quat_round_trips_to_same_rotation(_rotation_matrix_from_axis_angle((0.0, 1.0, 0.0), 179.0))


def test_matrix_to_quat_round_trip_180deg_about_z_takes_zz_largest_branch():
    _assert_quat_round_trips_to_same_rotation(_rotation_matrix_from_axis_angle((0.0, 0.0, 1.0), 179.0))


def test_matrix_to_quat_round_trip_arbitrary_axis():
    _assert_quat_round_trips_to_same_rotation(_rotation_matrix_from_axis_angle((0.3, -0.7, 0.4), 137.0))


# ---------------------------------------------------------------------------
# normalize / look_at_rotation_matrix
# ---------------------------------------------------------------------------


def test_normalize_unit_length():
    result = clip_sim.normalize(np.array([3.0, 4.0, 0.0]))
    assert math.isclose(float(np.linalg.norm(result)), 1.0, abs_tol=1e-9)


def test_normalize_zero_vector_is_left_unchanged():
    result = clip_sim.normalize(np.array([0.0, 0.0, 0.0]))
    assert np.allclose(result, [0.0, 0.0, 0.0])


def test_look_at_rotation_forward_axis_points_at_target():
    camera_position = np.array([1.0, 0.0, 0.5])
    target_position = np.array([0.0, 0.0, 0.0])
    rotation = clip_sim.look_at_rotation_matrix(camera_position, target_position)
    forward_axis = rotation[:, 2]
    expected_forward = clip_sim.normalize(target_position - camera_position)
    assert np.allclose(forward_axis, expected_forward, atol=1e-9)


def test_look_at_rotation_is_orthonormal():
    rotation = clip_sim.look_at_rotation_matrix(np.array([0.6, -0.3, 0.4]), np.array([0.0, 0.0, 0.0]))
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
    assert math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# sample_fibonacci_hemisphere
# ---------------------------------------------------------------------------


def test_sample_fibonacci_hemisphere_respects_elevation_bounds():
    candidates = clip_sim.sample_fibonacci_hemisphere(
        (0.0, 0.0, 0.0), count=60, radius_m=0.35, min_elevation_deg=20.0, max_elevation_deg=70.0
    )
    assert len(candidates) > 0
    assert all(20.0 <= c.elevation_deg <= 70.0 for c in candidates)


def test_sample_fibonacci_hemisphere_points_lie_on_the_sphere_around_the_center():
    center = (0.45, -0.10, 0.75)
    radius = 0.35
    candidates = clip_sim.sample_fibonacci_hemisphere(center, count=40, radius_m=radius)
    for candidate in candidates:
        distance = math.dist(candidate.position_xyz, center)
        assert math.isclose(distance, radius, rel_tol=1e-6)


def test_sample_fibonacci_hemisphere_cameras_look_toward_the_center():
    center = (0.0, 0.0, 0.0)
    candidates = clip_sim.sample_fibonacci_hemisphere(center, count=20, radius_m=0.5)
    for candidate in candidates:
        rotation = clip_sim.look_at_rotation_matrix(np.asarray(candidate.position_xyz), np.asarray(center))
        expected_quat = clip_sim.matrix_to_quat_xyzw(rotation)
        assert np.allclose(candidate.orientation_xyzw, expected_quat, atol=1e-9)


# ---------------------------------------------------------------------------
# Allow running as a plain script (no pytest required).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_functions = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    passed, failed = 0, 0
    for test_function in test_functions:
        try:
            test_function()
            print(f"PASS  {test_function.__name__}")
            passed += 1
        except AssertionError as exc:
            print(f"FAIL  {test_function.__name__}: {exc}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {passed + failed}")
    sys.exit(1 if failed else 0)
