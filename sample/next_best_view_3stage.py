"""Three-stage next-best-view search on top of the existing reachability filter.

The rest of this repository (workcell_config.py / viewpoint_reachability.py /
pybullet_tabletop_ur5e_eye_in_hand.py) already answers "can the arm reach this
candidate viewpoint?" via UR5EyeInHandPyBulletEnv.filter_reachable_viewpoints().

This script adds the piece that isn't built yet: a smarter way to pick *which*
viewpoint to go to, instead of one flat weighted score over every candidate.
It follows the staged approach described in the project slides:

    1. Coarse hemisphere search  -- sample broadly over the object, cheap score
    2. Local refinement          -- sample densely near the best coarse result
    3. Fine geometric alignment  -- small perturbations, precise scoring

Similarity between a candidate's rendered wrist-camera image and a target
image is scored with a combination of ZNCC (zero-mean normalized
cross-correlation) and color-MAE (1 - normalized mean absolute error), using
the same formulas already documented in this repository's main README under
"Current Similarity Metrics".

Every candidate viewpoint is still passed through the existing PyBullet
reachability filter first (IK + joint limits + collision + line-of-sight), so
this never proposes a pose the arm cannot actually reach.

Usage (from the repository root, with the project's conda/venv active):

    python sample/next_best_view_3stage.py --headless

By default it renders its own stand-in target image from a fixed reference
viewpoint, so it runs end-to-end with no extra files. To match a real photo
instead, pass:

    python sample/next_best_view_3stage.py --headless --target-image path\\to\\photo.png

Run `python sample/next_best_view_3stage.py --help` for every option.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from pybullet_tabletop_ur5e_eye_in_hand import UR5EyeInHandPyBulletEnv
from viewpoint_reachability import (
    ReachabilityConfig,
    ViewpointCandidate,
    look_at_rotation_matrix,
    matrix_to_quaternion_xyzw,
    sample_fibonacci_viewpoints,
)
from workcell_config import DEFAULT_ROBOT_URDF, DEFAULT_WORKPIECE_PLY, OUTPUT_DIR


# ---------------------------------------------------------------------------
# Similarity metrics (formulas match this repository's main README).
# ---------------------------------------------------------------------------


def _to_gray_float(rgb: np.ndarray) -> np.ndarray:
    """Convert an HxWx3 uint8 RGB image to float32 grayscale."""

    return (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    )


def zncc_score(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation. 1.0 = perfect match, 0.0 = no correlation."""

    a = _to_gray_float(image_a).ravel()
    b = _to_gray_float(image_b).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def color_mae_score(image_a: np.ndarray, image_b: np.ndarray) -> float:
    """1 - normalized mean absolute error over RGB channels. 1.0 = identical images."""

    a = image_a.astype(np.float32)
    b = image_b.astype(np.float32)
    nmae = float(np.mean(np.abs(a - b) / 255.0))
    return 1.0 - nmae


def combined_similarity(image_a: np.ndarray, image_b: np.ndarray, zncc_weight: float = 0.6) -> float:
    """Weighted ZNCC + color-MAE similarity, roughly in [0, 1] (higher is better)."""

    zncc_normalized = 0.5 * (zncc_score(image_a, image_b) + 1.0)  # map [-1, 1] -> [0, 1]
    return zncc_weight * zncc_normalized + (1.0 - zncc_weight) * color_mae_score(image_a, image_b)


# ---------------------------------------------------------------------------
# Candidate sampling and evaluation.
# ---------------------------------------------------------------------------


@dataclass
class ScoredView:
    viewpoint: ViewpointCandidate
    joint_positions_rad: list[float]
    similarity: float
    image: np.ndarray


def sample_local_candidates(
    object_center_xyz: tuple[float, float, float],
    base_viewpoint: ViewpointCandidate,
    count: int,
    azimuth_window_deg: float,
    elevation_window_deg: float,
    radius_window_m: float,
    start_index: int,
) -> list[ViewpointCandidate]:
    """Jitter new candidates in a small window around an existing viewpoint."""

    rng = np.random.default_rng(seed=start_index)
    center = np.asarray(object_center_xyz, dtype=float)
    candidates: list[ViewpointCandidate] = []
    for offset in range(count):
        azimuth = math.radians(
            base_viewpoint.azimuth_deg + float(rng.uniform(-azimuth_window_deg, azimuth_window_deg))
        )
        elevation_deg = float(
            np.clip(
                base_viewpoint.elevation_deg
                + float(rng.uniform(-elevation_window_deg, elevation_window_deg)),
                5.0,
                85.0,
            )
        )
        elevation = math.radians(elevation_deg)
        radius = max(
            base_viewpoint.radius_m + float(rng.uniform(-radius_window_m, radius_window_m)),
            0.05,
        )
        horizontal = radius * math.cos(elevation)
        position = center + np.asarray(
            (
                horizontal * math.cos(azimuth),
                horizontal * math.sin(azimuth),
                radius * math.sin(elevation),
            ),
            dtype=float,
        )
        rotation = look_at_rotation_matrix(position, center)
        candidates.append(
            ViewpointCandidate(
                index=start_index + offset,
                position_xyz=tuple(float(value) for value in position),
                orientation_xyzw=matrix_to_quaternion_xyzw(rotation),
                radius_m=float(radius),
                azimuth_deg=float(math.degrees(azimuth)),
                elevation_deg=elevation_deg,
            )
        )
    return candidates


def evaluate_candidates(
    env: UR5EyeInHandPyBulletEnv,
    candidates: list[ViewpointCandidate],
    object_center: tuple[float, float, float],
    target_image: np.ndarray,
    config: ReachabilityConfig,
    score_fn=combined_similarity,
) -> list[ScoredView]:
    """Reachability-filter candidates, then score every reachable one against the target.

    Unreachable candidates never get a similarity score -- they are dropped by
    the existing filter_reachable_viewpoints() before any scoring happens.
    """

    if not candidates:
        return []
    report = env.filter_reachable_viewpoints(candidates, object_center, config)
    scored: list[ScoredView] = []
    original_joints = env.get_joint_positions()
    try:
        for solution in report.reachable:
            env._apply_joint_positions(solution.joint_positions_rad)
            capture = env.capture_wrist_camera()
            similarity = score_fn(capture.rgb, target_image)
            scored.append(
                ScoredView(
                    viewpoint=solution.viewpoint,
                    joint_positions_rad=solution.joint_positions_rad,
                    similarity=similarity,
                    image=capture.rgb,
                )
            )
    finally:
        env._apply_joint_positions(original_joints)
    scored.sort(key=lambda item: item.similarity, reverse=True)
    return scored


def build_default_target_image(
    env: UR5EyeInHandPyBulletEnv,
    object_center: tuple[float, float, float],
    config: ReachabilityConfig,
) -> np.ndarray:
    """Render a stand-in target image from one fixed, deterministic viewpoint.

    In real use you would pass --target-image pointing at an actual photo of
    the object taken from the pose you want the robot to reach. This fallback
    keeps the script runnable end-to-end without needing an external file.
    """

    reference_pool = sample_fibonacci_viewpoints(object_center_xyz=object_center, count=12)
    reference_viewpoint = reference_pool[3]
    report = env.filter_reachable_viewpoints([reference_viewpoint], object_center, config)
    if not report.reachable:
        raise RuntimeError(
            "Could not render a default target image: the fallback reference "
            "viewpoint is not reachable in this scene. Pass --target-image instead."
        )
    solution = report.reachable[0]
    original_joints = env.get_joint_positions()
    try:
        env._apply_joint_positions(solution.joint_positions_rad)
        capture = env.capture_wrist_camera()
    finally:
        env._apply_joint_positions(original_joints)
    return capture.rgb


# ---------------------------------------------------------------------------
# Staged search.
# ---------------------------------------------------------------------------


def run_three_stage_next_best_view(
    env: UR5EyeInHandPyBulletEnv,
    target_image: np.ndarray,
    reachability_config: ReachabilityConfig,
    coarse_count: int,
    refine_count: int,
    fine_count: int,
) -> dict:
    object_center = env.get_workpiece_center()

    # Stage 1: coarse hemisphere search. Cheap score (color-MAE only) over a
    # broad, evenly spread set of candidates -- just enough to find the right
    # general region, not the exact best pose.
    coarse_candidates = sample_fibonacci_viewpoints(object_center_xyz=object_center, count=coarse_count)
    print(f"[Stage 1] Coarse hemisphere search: {len(coarse_candidates)} candidates sampled ...")
    stage1_scored = evaluate_candidates(
        env, coarse_candidates, object_center, target_image, reachability_config, score_fn=color_mae_score
    )
    if not stage1_scored:
        raise RuntimeError("Stage 1 found no reachable candidates; cannot continue.")
    stage1_best = stage1_scored[0]
    print(
        f"[Stage 1] Best so far: index={stage1_best.viewpoint.index}, "
        f"azimuth={stage1_best.viewpoint.azimuth_deg:.1f} deg, "
        f"elevation={stage1_best.viewpoint.elevation_deg:.1f} deg, "
        f"score={stage1_best.similarity:.3f} "
        f"({len(stage1_scored)}/{coarse_count} reachable)"
    )

    # Stage 2: local refinement. Denser sampling in a window around the
    # coarse winner, scored with the full ZNCC + color-MAE metric.
    local_candidates = sample_local_candidates(
        object_center,
        stage1_best.viewpoint,
        refine_count,
        azimuth_window_deg=25.0,
        elevation_window_deg=20.0,
        radius_window_m=0.05,
        start_index=10_000,
    )
    print(f"[Stage 2] Local refinement: {len(local_candidates)} candidates sampled ...")
    stage2_scored = evaluate_candidates(
        env, local_candidates, object_center, target_image, reachability_config, score_fn=combined_similarity
    )
    stage2_best = stage2_scored[0] if stage2_scored else stage1_best
    print(
        f"[Stage 2] Best so far: index={stage2_best.viewpoint.index}, "
        f"azimuth={stage2_best.viewpoint.azimuth_deg:.1f} deg, "
        f"elevation={stage2_best.viewpoint.elevation_deg:.1f} deg, "
        f"score={stage2_best.similarity:.3f} "
        f"({len(stage2_scored)}/{refine_count} reachable)"
    )

    # Stage 3: fine geometric alignment. Small perturbations right around the
    # refined winner, same precise metric, picks the final answer.
    fine_candidates = sample_local_candidates(
        object_center,
        stage2_best.viewpoint,
        fine_count,
        azimuth_window_deg=6.0,
        elevation_window_deg=5.0,
        radius_window_m=0.015,
        start_index=20_000,
    )
    print(f"[Stage 3] Fine geometric alignment: {len(fine_candidates)} candidates sampled ...")
    stage3_scored = evaluate_candidates(
        env, fine_candidates, object_center, target_image, reachability_config, score_fn=combined_similarity
    )
    final_best = stage3_scored[0] if stage3_scored else stage2_best
    print(
        f"[Stage 3] FINAL: index={final_best.viewpoint.index}, "
        f"azimuth={final_best.viewpoint.azimuth_deg:.1f} deg, "
        f"elevation={final_best.viewpoint.elevation_deg:.1f} deg, "
        f"score={final_best.similarity:.3f} "
        f"({len(stage3_scored)}/{fine_count} reachable)"
    )

    return {
        "object_center_xyz": object_center,
        "stage1_best": stage1_best,
        "stage1_evaluated": len(stage1_scored),
        "stage2_best": stage2_best,
        "stage2_evaluated": len(stage2_scored),
        "stage3_best": final_best,
        "stage3_evaluated": len(stage3_scored),
    }


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Three-stage next-best-view search (coarse hemisphere search -> "
            "local refinement -> fine geometric alignment), scored with a "
            "ZNCC + color-MAE similarity metric, built on top of the existing "
            "PyBullet reachability filter."
        )
    )
    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT_URDF)
    parser.add_argument("--workpiece-ply", type=Path, default=DEFAULT_WORKPIECE_PLY)
    parser.add_argument("--workpiece-unit-scale", type=float, default=0.001)
    parser.add_argument("--workpiece-rotation-z", type=float, default=0.0)
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run without the PyBullet GUI window (default: on).",
    )
    parser.add_argument(
        "--gui",
        dest="headless",
        action="store_false",
        help="Open the PyBullet GUI window instead of running headless.",
    )
    parser.add_argument(
        "--target-image",
        type=Path,
        default=None,
        help="Photo/render to match against. Default: renders a stand-in target "
        "from a fixed reference viewpoint so the script runs with no extra files.",
    )
    parser.add_argument("--coarse-count", type=int, default=24, help="Stage 1 candidate count.")
    parser.add_argument("--refine-count", type=int, default=12, help="Stage 2 candidate count.")
    parser.add_argument("--fine-count", type=int, default=10, help="Stage 3 candidate count.")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "next_best_view_3stage_report.json",
        help="Where to save the staged result report (JSON).",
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

    try:
        object_center = env.get_workpiece_center()

        if args.target_image is not None:
            target_image = np.asarray(Image.open(args.target_image).convert("RGB"))
        else:
            print("No --target-image given; rendering a stand-in target from a fixed reference viewpoint ...")
            target_image = build_default_target_image(env, object_center, config)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            target_save_path = args.output.parent / "next_best_view_3stage_target.png"
            Image.fromarray(target_image).save(target_save_path)
            print(f"Saved stand-in target image to: {target_save_path}")

        start_time = time.monotonic()
        result = run_three_stage_next_best_view(
            env,
            target_image,
            config,
            coarse_count=args.coarse_count,
            refine_count=args.refine_count,
            fine_count=args.fine_count,
        )
        elapsed = time.monotonic() - start_time

        final = result["stage3_best"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        final_image_path = args.output.parent / "next_best_view_3stage_final.png"
        Image.fromarray(final.image).save(final_image_path)

        def _stage_summary(best: ScoredView, evaluated: int, requested: int, metric: str) -> dict:
            return {
                "candidates_sampled": requested,
                "candidates_reachable": evaluated,
                "score_metric": metric,
                "best_index": best.viewpoint.index,
                "best_score": best.similarity,
                "best_azimuth_deg": best.viewpoint.azimuth_deg,
                "best_elevation_deg": best.viewpoint.elevation_deg,
            }

        report = {
            "object_center_xyz": list(result["object_center_xyz"]),
            "elapsed_sec": elapsed,
            "stage1_coarse_hemisphere_search": _stage_summary(
                result["stage1_best"], result["stage1_evaluated"], args.coarse_count, "color_mae"
            ),
            "stage2_local_refinement": _stage_summary(
                result["stage2_best"], result["stage2_evaluated"], args.refine_count, "zncc_plus_color_mae"
            ),
            "stage3_fine_geometric_alignment": {
                **_stage_summary(final, result["stage3_evaluated"], args.fine_count, "zncc_plus_color_mae"),
                "best_position_xyz_m": list(final.viewpoint.position_xyz),
                "best_joint_positions_rad": list(final.joint_positions_rad),
            },
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

        print(f"\nSaved final wrist-camera image to: {final_image_path}")
        print(f"Saved staged next-best-view report to: {args.output}")
        print(
            f"\nFINAL next-best-view: index={final.viewpoint.index}, "
            f"azimuth={final.viewpoint.azimuth_deg:.1f} deg, "
            f"elevation={final.viewpoint.elevation_deg:.1f} deg, "
            f"similarity={final.similarity:.3f} -- reached in {elapsed:.2f} s through "
            f"{args.coarse_count} coarse -> {args.refine_count} refine -> {args.fine_count} fine candidates."
        )
    finally:
        env.physics.disconnect()


if __name__ == "__main__":
    main()
