"""Multi-view collision-free motion planning, built from scratch on top of
the ``ClipViewpointSimulation`` / ``OrbViewpointSimulation`` objects defined
in ``clip_sim.py`` and ``orb_sim.py``.

Shared by both scripts -- it is entirely method-agnostic: it only calls a small set of methods that any
``*ViewpointSimulation`` class exposes (``check_reachable``,
``apply_joint_positions``, ``has_collision``, ``get_joint_positions``,
``reset_to_home``, and the joint-limit lists), and reads a generic
``.similarity`` field off whatever scored the views (CLIP cosine similarity
in clip_sim.py, ORB+RANSAC inlier ratio in orb_sim.py) -- it never depends
on how that score was computed.

What this adds on top of the next-best-view search:

1. ``select_best_views`` -- out of every reachable, scored candidate the
   search already evaluated, pick a handful of the best ones that are also
   spread apart on the hemisphere (not clustered around a single point), so
   connecting them traces a real route across the dome rather than sitting
   in one spot.
2. ``plan_view_sequence`` / ``plan_segment`` -- connect those chosen
   viewpoints in order with a collision-checked joint-space path: try a
   direct linear interpolation between each pair of joint configurations
   first, and if any waypoint along the way collides (self-collision, or
   with the table/workpiece), retry through a randomized detour waypoint
   until a collision-free path is found (or attempts run out, in which case
   the segment is honestly reported as not collision-free rather than
   silently accepted).
3. ``visualize_hemisphere_route`` -- render the sampled hemisphere of
   camera viewpoints (colored by reachability) with the planned route drawn
   and numbered on top of it, saved as a PNG.
"""

from __future__ import annotations

import math
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless-safe: never try to open a GUI window to plot.
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1. Picking a handful of best, spread-out viewpoints.
# ---------------------------------------------------------------------------


def _angular_distance_deg(view_a: Any, view_b: Any) -> float:
    """Rough angular separation between two views' hemisphere positions."""

    delta_azimuth = abs((view_a.candidate.azimuth_deg - view_b.candidate.azimuth_deg + 180.0) % 360.0 - 180.0)
    delta_elevation = abs(view_a.candidate.elevation_deg - view_b.candidate.elevation_deg)
    return math.hypot(delta_azimuth, delta_elevation)


def select_best_views(pool: list[Any], num_views: int, min_separation_deg: float = 15.0) -> list[Any]:
    """Pick up to `num_views` of the highest-similarity views from `pool`,
    preferring ones at least `min_separation_deg` apart from every view
    already chosen. If the separation constraint leaves fewer than
    `num_views` picked, the remaining slots are filled with the next-best
    views regardless of separation (so the route is never emptier than the
    pool allows)."""

    ranked = sorted(pool, key=lambda view: view.similarity, reverse=True)
    chosen: list[Any] = []
    chosen_indices: set[int] = set()

    for view in ranked:
        if len(chosen) >= num_views:
            break
        if view.candidate.index in chosen_indices:
            continue
        if all(_angular_distance_deg(view, picked) >= min_separation_deg for picked in chosen):
            chosen.append(view)
            chosen_indices.add(view.candidate.index)

    if len(chosen) < num_views:
        for view in ranked:
            if len(chosen) >= num_views:
                break
            if view.candidate.index in chosen_indices:
                continue
            chosen.append(view)
            chosen_indices.add(view.candidate.index)

    return chosen


# ---------------------------------------------------------------------------
# 2. Connecting the chosen viewpoints with a collision-checked joint path.
# ---------------------------------------------------------------------------


def _linear_joint_path(start: list[float], end: list[float], steps: int) -> list[tuple[float, ...]]:
    start_arr = np.asarray(start, dtype=float)
    end_arr = np.asarray(end, dtype=float)
    steps = max(int(steps), 2)
    return [tuple((start_arr + (end_arr - start_arr) * t).tolist()) for t in np.linspace(0.0, 1.0, steps)]


def _path_is_collision_free(sim: Any, path: list[tuple[float, ...]]) -> bool:
    for joint_positions in path:
        sim.apply_joint_positions(list(joint_positions))
        if sim.has_collision():
            return False
    return True


def plan_segment(
    sim: Any,
    start_joints: list[float],
    end_joints: list[float],
    steps: int = 24,
    max_detour_attempts: int = 20,
    rng: np.random.Generator | None = None,
) -> dict:
    """Plan a collision-checked joint-space path from `start_joints` to
    `end_joints`. Tries the direct linear path first; if it collides,
    retries through a randomized detour waypoint (clipped to the arm's
    joint limits) until a fully collision-free path is found or
    `max_detour_attempts` is exhausted."""

    rng = rng if rng is not None else np.random.default_rng()

    direct_path = _linear_joint_path(start_joints, end_joints, steps)
    if _path_is_collision_free(sim, direct_path):
        return {"path": direct_path, "collision_free": True, "used_detour": False, "attempts": 1}

    lower = np.asarray(sim.arm_joint_lower_limits, dtype=float)
    upper = np.asarray(sim.arm_joint_upper_limits, dtype=float)
    straight_midpoint = (np.asarray(start_joints, dtype=float) + np.asarray(end_joints, dtype=float)) / 2.0

    for attempt in range(2, max_detour_attempts + 2):
        jitter = rng.uniform(-0.6, 0.6, size=straight_midpoint.shape)
        detour_midpoint = np.clip(straight_midpoint + jitter, lower, upper)

        first_half = _linear_joint_path(start_joints, detour_midpoint.tolist(), max(steps // 2, 4))
        second_half = _linear_joint_path(detour_midpoint.tolist(), end_joints, max(steps // 2, 4))

        if _path_is_collision_free(sim, first_half) and _path_is_collision_free(sim, second_half):
            return {
                "path": first_half + second_half[1:],
                "collision_free": True,
                "used_detour": True,
                "attempts": attempt,
            }

    # Every attempt still collided -- report the direct path but flag it
    # honestly rather than pretending the route is clear.
    return {"path": direct_path, "collision_free": False, "used_detour": False, "attempts": max_detour_attempts + 1}


def plan_view_sequence(sim: Any, ordered_views: list[Any], steps_per_segment: int = 24, seed: int = 0) -> dict:
    """Connect `ordered_views` (a list of EvaluatedView-like objects, each
    with `.joint_positions_rad` and `.candidate.index`) into one route,
    planning each consecutive segment with `plan_segment`. Leaves the arm at
    the last view's joint configuration -- call `sim.reset_to_home()`
    afterwards if that matters to the caller."""

    rng = np.random.default_rng(seed)
    segments: list[dict] = []
    full_path: list[tuple[float, ...]] = []

    for i in range(len(ordered_views) - 1):
        start_joints = ordered_views[i].joint_positions_rad
        end_joints = ordered_views[i + 1].joint_positions_rad
        segment = plan_segment(sim, start_joints, end_joints, steps=steps_per_segment, rng=rng)
        segments.append(
            {
                "from_view_index": ordered_views[i].candidate.index,
                "to_view_index": ordered_views[i + 1].candidate.index,
                "collision_free": segment["collision_free"],
                "used_detour": segment["used_detour"],
                "attempts": segment["attempts"],
                "waypoints": len(segment["path"]),
            }
        )
        full_path.extend(segment["path"] if i == 0 else segment["path"][1:])

    return {
        "segments": segments,
        "full_path": full_path,
        "all_segments_collision_free": all(segment["collision_free"] for segment in segments) if segments else True,
    }


# ---------------------------------------------------------------------------
# Lightweight reachability-only sampling, just to draw the hemisphere.
# ---------------------------------------------------------------------------


def evaluate_reachability_for_visualization(sim: Any, candidates: list[Any], object_center_xyz: tuple[float, float, float]) -> list[dict]:
    """Check reachability only (no rendering, no scoring) for a batch of
    candidates, purely so the hemisphere plot has a background of sampled
    points to show. Resets the arm to home when done."""

    seed = list(sim.get_joint_positions())
    samples: list[dict] = []
    for candidate in candidates:
        reachable = sim.check_reachable(candidate, object_center_xyz, seed) is not None
        samples.append({"position": candidate.position_xyz, "reachable": reachable})
    sim.reset_to_home()
    return samples


# ---------------------------------------------------------------------------
# 3. The hemisphere + route plot.
# ---------------------------------------------------------------------------


def visualize_hemisphere_route(
    object_center_xyz: tuple[float, float, float],
    background_samples: list[dict],
    chosen_views: list[Any],
    output_path,
) -> None:
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    unreachable = np.array([s["position"] for s in background_samples if not s["reachable"]])
    reachable = np.array([s["position"] for s in background_samples if s["reachable"]])

    if unreachable.size:
        ax.scatter(unreachable[:, 0], unreachable[:, 1], unreachable[:, 2], c="lightgray", s=10, alpha=0.5, label="unreachable")
    if reachable.size:
        ax.scatter(reachable[:, 0], reachable[:, 1], reachable[:, 2], c="steelblue", s=16, alpha=0.75, label="reachable")

    if len(chosen_views) >= 1:
        route = np.array([view.candidate.position_xyz for view in chosen_views])
        if len(chosen_views) >= 2:
            ax.plot(route[:, 0], route[:, 1], route[:, 2], c="crimson", linewidth=2.5, zorder=5)
        ax.scatter(route[:, 0], route[:, 1], route[:, 2], c="crimson", s=90, marker="o", zorder=6, label="planned route")
        for order, view in enumerate(chosen_views, start=1):
            ax.text(*view.candidate.position_xyz, f"  {order}", color="crimson", fontsize=9, zorder=7)

    center = np.asarray(object_center_xyz, dtype=float)
    ax.scatter([center[0]], [center[1]], [center[2]], c="black", marker="*", s=160, label="object center", zorder=6)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Sampled hemisphere of camera viewpoints + planned collision-free route")
    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=22.0, azim=-60.0)
    fig.tight_layout()

    output_path = output_path if hasattr(output_path, "parent") else __import__("pathlib").Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
