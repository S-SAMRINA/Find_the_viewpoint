"""Unit tests for motion_planning.py.

These tests do NOT need pybullet, ORB/opencv, or a GPU -- they use small
fake stand-ins for the pieces of ``OrbViewpointSimulation`` that
``motion_planning.py`` actually calls (``apply_joint_positions``,
``has_collision``, ``get_joint_positions``, ``reset_to_home``,
``check_reachable``, and the joint-limit lists), so the view-selection and
path-planning logic can be checked in isolation, quickly, anywhere.
motion_planning.py is shared by clip_sim.py and orb_sim.py.

Run with:
    python -m pytest tests/test_motion_planning.py -v
or, with no pytest installed:
    python tests/test_motion_planning.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sample"))

import motion_planning as mp


# ---------------------------------------------------------------------------
# Minimal fakes standing in for orb_sim.py's ViewpointCandidate/EvaluatedView
# and OrbViewpointSimulation, so these tests don't need pybullet installed.
# ---------------------------------------------------------------------------


@dataclass
class FakeCandidate:
    index: int
    azimuth_deg: float
    elevation_deg: float
    position_xyz: tuple[float, float, float]


@dataclass
class FakeView:
    candidate: FakeCandidate
    similarity: float
    joint_positions_rad: list[float] = field(default_factory=lambda: [0.0] * 6)


class FakeSim:
    """A 2-joint stand-in robot. ``collision_zone`` decides which joint-space
    points count as a collision, so tests can force a segment to require a
    detour and check that the detour logic actually finds a way around it."""

    def __init__(self, collision_zone=None, num_joints: int = 2):
        self.collision_zone = collision_zone or (lambda joints: False)
        self.arm_joint_lower_limits = [-3.14] * num_joints
        self.arm_joint_upper_limits = [3.14] * num_joints
        self._joint_positions = [0.0] * num_joints
        self.reset_count = 0

    def apply_joint_positions(self, joint_positions):
        self._joint_positions = list(joint_positions)

    def has_collision(self) -> bool:
        return bool(self.collision_zone(self._joint_positions))

    def get_joint_positions(self):
        return list(self._joint_positions)

    def reset_to_home(self):
        self._joint_positions = [0.0] * len(self._joint_positions)
        self.reset_count += 1

    def check_reachable(self, candidate, object_center_xyz, seed):
        # Reachable iff its own position isn't inside the collision zone --
        # good enough for exercising evaluate_reachability_for_visualization.
        return [0.0, 0.0] if not self.collision_zone(list(candidate.position_xyz)) else None


def _make_view(index: int, azimuth_deg: float, elevation_deg: float, similarity: float, joints=None) -> FakeView:
    position = (math.cos(math.radians(azimuth_deg)), math.sin(math.radians(azimuth_deg)), elevation_deg / 90.0)
    return FakeView(
        candidate=FakeCandidate(index=index, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg, position_xyz=position),
        similarity=similarity,
        joint_positions_rad=joints if joints is not None else [0.0, 0.0],
    )


# ---------------------------------------------------------------------------
# select_best_views
# ---------------------------------------------------------------------------


def test_select_best_views_picks_highest_similarity_first():
    pool = [_make_view(i, azimuth_deg=i * 60.0, elevation_deg=45.0, similarity=1.0 - 0.01 * i) for i in range(6)]
    chosen = mp.select_best_views(pool, num_views=3, min_separation_deg=15.0)
    assert len(chosen) == 3
    # Views are spread 60 deg apart already, so separation is never violated
    # and the top 3 by similarity (indices 0, 1, 2) should win outright.
    assert [view.candidate.index for view in chosen] == [0, 1, 2]


def test_select_best_views_enforces_separation():
    # Two near-duplicate high-similarity views 5 deg apart, plus a third,
    # well-separated, slightly-lower-similarity view.
    pool = [
        _make_view(0, azimuth_deg=0.0, elevation_deg=45.0, similarity=0.99),
        _make_view(1, azimuth_deg=5.0, elevation_deg=45.0, similarity=0.98),  # too close to view 0
        _make_view(2, azimuth_deg=90.0, elevation_deg=45.0, similarity=0.90),
    ]
    chosen = mp.select_best_views(pool, num_views=2, min_separation_deg=15.0)
    chosen_indices = {view.candidate.index for view in chosen}
    # View 1 must be skipped in favor of view 2, since it's within the
    # separation radius of the already-chosen view 0.
    assert chosen_indices == {0, 2}


def test_select_best_views_relaxes_separation_if_pool_too_small():
    # Only 2 candidates, both within the separation radius of each other --
    # the function should still return both rather than just 1.
    pool = [
        _make_view(0, azimuth_deg=0.0, elevation_deg=45.0, similarity=0.99),
        _make_view(1, azimuth_deg=5.0, elevation_deg=45.0, similarity=0.98),
    ]
    chosen = mp.select_best_views(pool, num_views=2, min_separation_deg=15.0)
    assert len(chosen) == 2


def test_select_best_views_never_duplicates_an_index():
    pool = [_make_view(i, azimuth_deg=i * 5.0, elevation_deg=45.0, similarity=1.0 - 0.001 * i) for i in range(10)]
    chosen = mp.select_best_views(pool, num_views=5, min_separation_deg=1.0)
    indices = [view.candidate.index for view in chosen]
    assert len(indices) == len(set(indices))


# ---------------------------------------------------------------------------
# plan_segment / plan_view_sequence
# ---------------------------------------------------------------------------


def test_plan_segment_direct_path_when_no_collision():
    sim = FakeSim(collision_zone=lambda joints: False)
    result = mp.plan_segment(sim, [0.0, 0.0], [1.0, 1.0], steps=10)
    assert result["collision_free"] is True
    assert result["used_detour"] is False
    assert result["attempts"] == 1
    assert len(result["path"]) == 10


def test_plan_segment_finds_detour_around_a_blocked_midpoint():
    # Block a small box around the straight-line midpoint (0.5, 0.5) only.
    def collision_zone(joints):
        x, y = joints[0], joints[1]
        return abs(x - 0.5) < 0.15 and abs(y - 0.5) < 0.15

    sim = FakeSim(collision_zone=collision_zone)
    rng = np.random.default_rng(0)
    result = mp.plan_segment(sim, [0.0, 0.0], [1.0, 1.0], steps=10, max_detour_attempts=50, rng=rng)
    assert result["collision_free"] is True
    assert result["used_detour"] is True


def test_plan_segment_reports_failure_honestly_when_unreachable():
    # A wall the straight path AND every clipped-random detour must cross:
    # collision for every y in a band, at every x -- there is no way around.
    sim = FakeSim(collision_zone=lambda joints: 0.3 < joints[1] < 0.7)
    rng = np.random.default_rng(0)
    result = mp.plan_segment(sim, [0.0, 0.0], [1.0, 1.0], steps=10, max_detour_attempts=15, rng=rng)
    assert result["collision_free"] is False


def test_plan_view_sequence_chains_segments_and_dedupes_shared_waypoints():
    sim = FakeSim(collision_zone=lambda joints: False)
    views = [_make_view(i, azimuth_deg=i * 30.0, elevation_deg=45.0, similarity=0.9, joints=[float(i), 0.0]) for i in range(4)]
    plan = mp.plan_view_sequence(sim, views, steps_per_segment=5, seed=1)
    assert len(plan["segments"]) == 3
    assert plan["all_segments_collision_free"] is True
    # Each segment contributes `steps` points, but consecutive segments share
    # their boundary waypoint, so the total should be steps + (steps-1)*2,
    # not steps*3.
    assert len(plan["full_path"]) == 5 + 4 + 4


def test_plan_view_sequence_single_view_has_no_segments():
    sim = FakeSim()
    plan = mp.plan_view_sequence(sim, [_make_view(0, 0.0, 45.0, 0.9)], steps_per_segment=5)
    assert plan["segments"] == []
    assert plan["all_segments_collision_free"] is True


# ---------------------------------------------------------------------------
# evaluate_reachability_for_visualization
# ---------------------------------------------------------------------------


def test_evaluate_reachability_for_visualization_flags_blocked_region_and_resets_home():
    def collision_zone(position):
        return position[0] > 0.5

    sim = FakeSim(collision_zone=collision_zone)
    candidates = [FakeCandidate(index=i, azimuth_deg=0.0, elevation_deg=45.0, position_xyz=(x, 0.0, 0.0)) for i, x in enumerate([0.0, 0.4, 0.6, 0.9])]
    samples = mp.evaluate_reachability_for_visualization(sim, candidates, object_center_xyz=(0.0, 0.0, 0.0))
    reachable_flags = [s["reachable"] for s in samples]
    assert reachable_flags == [True, True, False, False]
    assert sim.reset_count == 1


# ---------------------------------------------------------------------------
# visualize_hemisphere_route (smoke test: it should just not crash and
# should produce a real, non-empty PNG file).
# ---------------------------------------------------------------------------


def test_visualize_hemisphere_route_writes_a_png(tmp_path=None):
    import tempfile

    background = [
        {"position": (0.3, 0.1, 0.2), "reachable": True},
        {"position": (-0.2, 0.3, 0.1), "reachable": True},
        {"position": (0.1, -0.3, 0.05), "reachable": False},
    ]
    route = [_make_view(i, azimuth_deg=i * 45.0, elevation_deg=60.0, similarity=0.9) for i in range(4)]

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "hemisphere_route.png"
        mp.visualize_hemisphere_route(object_center_xyz=(0.0, 0.0, 0.0), background_samples=background, chosen_views=route, output_path=output_path)
        assert output_path.exists()
        assert output_path.stat().st_size > 0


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
