"""Step 3 + 4: chain several next-best-views into one route, with real path planning.

`next_best_view_3stage.py` finds ONE best viewpoint. This script builds on top
of it (imports it directly, does not duplicate its scoring logic) to do two
more things that were not built yet:

  Step 3 -- pick a small SEQUENCE of viewpoints, not just one: the best match
            to the target, plus more views chosen to also be usefully
            different from the ones already picked (so the sequence actually
            covers the object, instead of clustering around one spot).

  Step 4 -- for every hop in that sequence (current pose -> view 1 -> view 2
            -> ...), actually plan and validate a collision-checked path
            between the two joint configurations, not just confirm each
            endpoint is individually reachable.

No CuRobo / GPU is used anywhere in this file. Path planning is CPU-only,
built on PyBullet's own collision checker, reusing this repo's existing
`UR5EyeInHandPyBulletEnv.validate_joint_trajectory()` (already used elsewhere
in this repo to double check CuRobo's paths) as the validator:

  1. Try the direct straight line in joint space between the two endpoints,
     densely sub-sampled and collision-checked.
  2. If that's blocked, try a randomized one-waypoint "detour": a random
     in-between configuration, with each half re-validated the same way.
     Keep the first detour where both halves come back clean.

Both endpoints of every hop are already known to be individually
collision-free (they passed the existing reachability filter), so this stays
a modest, tractable planning problem well suited to a laptop CPU.

Usage (from the repository root, with the project's conda/venv active):

    python sample/next_best_view_sequence.py --headless --num-views 3

Run `python sample/next_best_view_sequence.py --help` for every option.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from next_best_view_3stage import (
    ScoredView,
    build_default_target_image,
    combined_similarity,
    evaluate_candidates,
    sample_local_candidates,
)
from pybullet_tabletop_ur5e_eye_in_hand import UR5EyeInHandPyBulletEnv
from viewpoint_reachability import ReachabilityConfig, ViewpointCandidate, sample_fibonacci_viewpoints
from workcell_config import DEFAULT_ROBOT_URDF, DEFAULT_WORKPIECE_PLY, OUTPUT_DIR


# ---------------------------------------------------------------------------
# Step 3: pick a sequence of views, not just one.
# ---------------------------------------------------------------------------


def _angular_separation_deg(first: ViewpointCandidate, second: ViewpointCandidate) -> float:
    """Rough angular distance between two viewpoints' directions around the object."""

    azimuth_diff = abs(((first.azimuth_deg - second.azimuth_deg) + 180.0) % 360.0 - 180.0)
    elevation_diff = abs(first.elevation_deg - second.elevation_deg)
    return math.hypot(azimuth_diff, elevation_diff)


def select_diverse_sequence(
    scored_candidates: list[ScoredView],
    num_views: int,
    diversity_weight: float = 0.35,
) -> list[ScoredView]:
    """Greedily pick views that are both a good target match AND spread apart.

    The first pick is always the single best match. Every pick after that
    balances match quality against how different (in viewing angle) it is
    from everything already chosen -- the same target-match + diversity idea
    from the project's own Level 5 next-best-view scoring, applied here on
    top of the image-similarity-scored, reachability-filtered candidate pool.
    """

    if not scored_candidates:
        return []
    remaining = sorted(scored_candidates, key=lambda item: item.similarity, reverse=True)
    selected = [remaining.pop(0)]
    while len(selected) < num_views and remaining:
        best_item, best_score = None, -math.inf
        for item in remaining:
            nearest_separation = min(
                _angular_separation_deg(item.viewpoint, chosen.viewpoint) for chosen in selected
            )
            novelty = min(nearest_separation / 90.0, 1.0)
            score = (1.0 - diversity_weight) * item.similarity + diversity_weight * novelty
            if score > best_score:
                best_item, best_score = item, score
        remaining.remove(best_item)
        selected.append(best_item)
    return selected


def refine_selected_views(
    env: UR5EyeInHandPyBulletEnv,
    object_center: tuple[float, float, float],
    target_image: np.ndarray,
    config: ReachabilityConfig,
    coarse_selection: list[ScoredView],
    refine_count: int,
    fine_count: int,
) -> list[ScoredView]:
    """Run the same local-refinement / fine-alignment stages on each picked view."""

    refined: list[ScoredView] = []
    for slot, coarse_view in enumerate(coarse_selection):
        local_candidates = sample_local_candidates(
            object_center,
            coarse_view.viewpoint,
            refine_count,
            azimuth_window_deg=25.0,
            elevation_window_deg=20.0,
            radius_window_m=0.05,
            start_index=30_000 + slot * 1_000,
        )
        refine_scored = evaluate_candidates(
            env, local_candidates, object_center, target_image, config, score_fn=combined_similarity
        )
        base = refine_scored[0] if refine_scored else coarse_view

        fine_candidates = sample_local_candidates(
            object_center,
            base.viewpoint,
            fine_count,
            azimuth_window_deg=6.0,
            elevation_window_deg=5.0,
            radius_window_m=0.015,
            start_index=40_000 + slot * 1_000,
        )
        fine_scored = evaluate_candidates(
            env, fine_candidates, object_center, target_image, config, score_fn=combined_similarity
        )
        refined.append(fine_scored[0] if fine_scored else base)
    return refined


def order_sequence_by_travel(start_joints: list[float], views: list[ScoredView]) -> list[ScoredView]:
    """Greedy nearest-neighbor ordering, so the arm always moves to the closest
    remaining view next instead of jumping around."""

    remaining = list(views)
    ordered: list[ScoredView] = []
    current = np.asarray(start_joints, dtype=float)
    while remaining:
        nearest = min(
            remaining, key=lambda item: float(np.linalg.norm(np.asarray(item.joint_positions_rad) - current))
        )
        ordered.append(nearest)
        current = np.asarray(nearest.joint_positions_rad)
        remaining.remove(nearest)
    return ordered


# ---------------------------------------------------------------------------
# Step 4: CPU-only path planning between two already-reachable poses.
# ---------------------------------------------------------------------------


def plan_hop_path(
    env: UR5EyeInHandPyBulletEnv,
    start_joints: list[float],
    goal_joints: list[float],
    clearance_m: float,
    joint_lower: list[float],
    joint_upper: list[float],
    straight_line_steps: int = 64,
    max_step_rad: float = 0.02,
    bridge_attempts: int = 200,
    seed: int = 0,
) -> tuple[list[list[float]] | None, str | None, dict]:
    """Plan + validate a collision-checked joint-space path for one hop.

    No GPU / CuRobo. Uses this repo's own `validate_joint_trajectory()` as the
    ground-truth collision check (dense sub-0.02 rad steps, same as elsewhere
    in this repo):

      1. Try the direct straight line first (cheap).
      2. If blocked, try up to `bridge_attempts` random single-waypoint
         detours, each re-validated on both halves.

    Returns (waypoints, method, diagnostics). `waypoints` is None if nothing
    collision-free was found within budget -- that is reported, not hidden.
    """

    start = np.asarray(start_joints, dtype=float)
    goal = np.asarray(goal_joints, dtype=float)

    direct = np.linspace(start, goal, straight_line_steps)
    direct_result = env.validate_joint_trajectory(direct, clearance_m, max_joint_step_rad=max_step_rad)
    if direct_result.valid:
        return (
            direct.tolist(),
            "straight_line",
            {
                "samples_checked": direct_result.samples_checked,
                "minimum_clearance_m": direct_result.minimum_clearance_m,
            },
        )

    rng = np.random.default_rng(seed)
    lower = np.asarray(joint_lower, dtype=float)
    upper = np.asarray(joint_upper, dtype=float)
    midpoint_center = 0.5 * (start + goal)
    spread = 0.35 * np.maximum(upper - lower, 1e-6)

    for attempt in range(bridge_attempts):
        detour = np.clip(midpoint_center + rng.normal(scale=spread), lower, upper)
        first_half = np.linspace(start, detour, max(straight_line_steps // 2, 2))
        second_half = np.linspace(detour, goal, max(straight_line_steps // 2, 2))
        first_result = env.validate_joint_trajectory(first_half, clearance_m, max_joint_step_rad=max_step_rad)
        if not first_result.valid:
            continue
        second_result = env.validate_joint_trajectory(second_half, clearance_m, max_joint_step_rad=max_step_rad)
        if not second_result.valid:
            continue
        waypoints = np.vstack((first_half, second_half))
        return (
            waypoints.tolist(),
            f"bridge_detour_attempt_{attempt + 1}",
            {
                "samples_checked": first_result.samples_checked + second_result.samples_checked,
                "minimum_clearance_m": min(first_result.minimum_clearance_m, second_result.minimum_clearance_m),
            },
        )

    return (
        None,
        None,
        {
            "straight_line_failure_reason": direct_result.failure_reason,
            "bridge_attempts_tried": bridge_attempts,
        },
    )


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Chain several next-best-views into one route (step 3), and plan a "
            "collision-checked, CPU-only path for every hop (step 4). No GPU / "
            "CuRobo required."
        )
    )
    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT_URDF)
    parser.add_argument("--workpiece-ply", type=Path, default=DEFAULT_WORKPIECE_PLY)
    parser.add_argument("--workpiece-unit-scale", type=float, default=0.001)
    parser.add_argument("--workpiece-rotation-z", type=float, default=0.0)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--target-image", type=Path, default=None)
    parser.add_argument("--num-views", type=int, default=3, help="How many views in the sequence.")
    parser.add_argument("--coarse-count", type=int, default=40, help="Shared coarse candidate pool size.")
    parser.add_argument("--refine-count", type=int, default=12, help="Per-view local refinement count.")
    parser.add_argument("--fine-count", type=int, default=10, help="Per-view fine alignment count.")
    parser.add_argument("--diversity-weight", type=float, default=0.35)
    parser.add_argument("--clearance-m", type=float, default=0.005)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "next_best_view_sequence_report.json",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if not args.robot_urdf.exists():
        raise FileNotFoundError(f"Robot URDF not found: {args.robot_urdf}")
    if not args.workpiece_ply.exists():
        raise FileNotFoundError(f"Workpiece PLY not found: {args.workpiece_ply}")

    env = UR5EyeInHandPyBulletEnv(
        robot_urdf=args.robot_urdf.resolve(),
        workpiece_ply=args.workpiece_ply.resolve(),
        workpiece_unit_scale=args.workpiece_unit_scale,
        workpiece_rotation_z_deg=args.workpiece_rotation_z,
        gui=not args.headless,
    )
    env.print_scene_summary()
    config = ReachabilityConfig()
    start_joints = env.get_joint_positions()

    try:
        object_center = env.get_workpiece_center()
        start_camera_position_xyz_m, _ = env.get_wrist_camera_pose()

        if args.target_image is not None:
            target_image = np.asarray(Image.open(args.target_image).convert("RGB"))
        else:
            print("No --target-image given; rendering a stand-in target from a fixed reference viewpoint ...")
            target_image = build_default_target_image(env, object_center, config)

        # Step 3a: score one shared coarse pool against the target.
        coarse_pool = sample_fibonacci_viewpoints(object_center_xyz=object_center, count=args.coarse_count)
        print(f"[Step 3] Scoring {len(coarse_pool)} coarse candidates against the target ...")
        scored_pool = evaluate_candidates(
            env, coarse_pool, object_center, target_image, config, score_fn=combined_similarity
        )
        if not scored_pool:
            raise RuntimeError("No reachable candidates found; cannot build a sequence.")
        print(f"[Step 3] {len(scored_pool)}/{len(coarse_pool)} reachable.")

        # Step 3b: pick a diverse sequence, then refine each pick.
        coarse_selection = select_diverse_sequence(scored_pool, args.num_views, args.diversity_weight)
        print(f"[Step 3] Picked {len(coarse_selection)} views (best match + diverse coverage).")
        refined_selection = refine_selected_views(
            env, object_center, target_image, config, coarse_selection, args.refine_count, args.fine_count
        )

        # Step 3c: order into a sensible travel route from the current pose.
        ordered_views = order_sequence_by_travel(start_joints, refined_selection)
        for slot, view in enumerate(ordered_views, start=1):
            print(
                f"[Step 3] Stop {slot}: index={view.viewpoint.index}, "
                f"azimuth={view.viewpoint.azimuth_deg:.1f} deg, "
                f"elevation={view.viewpoint.elevation_deg:.1f} deg, "
                f"score={view.similarity:.3f}"
            )

        # Step 4: plan + validate a collision-checked path for every hop.
        print("[Step 4] Planning a collision-checked path for each hop ...")
        hops = []
        current_joints = start_joints
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for slot, view in enumerate(ordered_views, start=1):
            waypoints, method, diagnostics = plan_hop_path(
                env,
                current_joints,
                view.joint_positions_rad,
                args.clearance_m,
                env.arm_joint_lower_limits,
                env.arm_joint_upper_limits,
                seed=slot,
            )
            hop_ok = waypoints is not None
            print(
                f"[Step 4] Hop {slot} ({'start' if slot == 1 else f'stop {slot - 1}'} -> stop {slot}): "
                + (f"OK via {method} ({len(waypoints)} waypoints)" if hop_ok else "BLOCKED -- no collision-free path found")
            )
            hops.append(
                {
                    "hop": slot,
                    "to_view_index": view.viewpoint.index,
                    "path_found": hop_ok,
                    "method": method,
                    "waypoint_count": len(waypoints) if hop_ok else 0,
                    "diagnostics": diagnostics,
                }
            )
            if hop_ok:
                current_joints = view.joint_positions_rad
                env._apply_joint_positions(current_joints)
                capture = env.capture_wrist_camera()
                Image.fromarray(capture.rgb).save(args.output.parent / f"next_best_view_sequence_stop{slot}.png")
            else:
                print(f"[Step 4] Stopping the route here -- hop {slot} could not be planned.")
                break

        selected_indices = {view.viewpoint.index for view in ordered_views}
        report = {
            "object_center_xyz": list(object_center),
            "start_camera_position_xyz_m": [float(value) for value in start_camera_position_xyz_m],
            "num_views_requested": args.num_views,
            "candidate_pool": [
                {
                    "index": item.viewpoint.index,
                    "position_xyz_m": list(item.viewpoint.position_xyz),
                    "azimuth_deg": item.viewpoint.azimuth_deg,
                    "elevation_deg": item.viewpoint.elevation_deg,
                    "radius_m": item.viewpoint.radius_m,
                    "similarity": item.similarity,
                    "selected": item.viewpoint.index in selected_indices,
                }
                for item in scored_pool
            ],
            "sequence": [
                {
                    "stop": slot,
                    "index": view.viewpoint.index,
                    "azimuth_deg": view.viewpoint.azimuth_deg,
                    "elevation_deg": view.viewpoint.elevation_deg,
                    "similarity": view.similarity,
                    "position_xyz_m": list(view.viewpoint.position_xyz),
                    "joint_positions_rad": list(view.joint_positions_rad),
                }
                for slot, view in enumerate(ordered_views, start=1)
            ],
            "hops": hops,
            "hops_completed": sum(1 for hop in hops if hop["path_found"]),
            "hops_total": len(ordered_views),
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"\nSaved sequence + path report to: {args.output}")
        print(
            f"Completed {report['hops_completed']}/{report['hops_total']} planned hops through the sequence."
        )
    finally:
        env.physics.disconnect()


if __name__ == "__main__":
    main()
