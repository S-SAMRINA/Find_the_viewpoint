"""Side-by-side comparison: the main simulator's baseline pick vs. this
extension's pick, on the exact same reachable candidate pool.

The main simulator's own reachability filter already ranks its reachable
candidates by `quality_score` -- how comfortable/safe the pose is for the
arm's joints (joint-limit margin, clearance, manipulability, travel). It
never looks at the camera image at all when picking a "best" viewpoint.

This extension instead scores candidates by how well the camera image from
that pose matches a target image (ZNCC + color-MAE).

This script runs BOTH rankings on the same pool of candidates and prints
which viewpoint each one picks -- concrete, runnable proof that they are
answering different questions and can pick different viewpoints.

No CuRobo / GPU.

Usage:

    python sample/compare_baseline_vs_extension.py --headless
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from next_best_view_3stage import build_default_target_image, combined_similarity, evaluate_candidates
from pybullet_tabletop_ur5e_eye_in_hand import UR5EyeInHandPyBulletEnv
from viewpoint_reachability import ReachabilityConfig, sample_fibonacci_viewpoints
from workcell_config import DEFAULT_ROBOT_URDF, DEFAULT_WORKPIECE_PLY, OUTPUT_DIR


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT_URDF)
    parser.add_argument("--workpiece-ply", type=Path, default=DEFAULT_WORKPIECE_PLY)
    parser.add_argument("--workpiece-unit-scale", type=float, default=0.001)
    parser.add_argument("--workpiece-rotation-z", type=float, default=0.0)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--target-image", type=Path, default=None)
    parser.add_argument("--coarse-count", type=int, default=40)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "baseline_vs_extension_comparison.json")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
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

        pool = sample_fibonacci_viewpoints(object_center_xyz=object_center, count=args.coarse_count)

        # Baseline: the main simulator's own filter, ranked by its existing
        # quality_score (arm mechanics only).
        report = env.filter_reachable_viewpoints(pool, object_center, config)
        if not report.reachable:
            raise RuntimeError("No reachable candidates in this pool.")
        baseline = report.reachable[0]  # already sorted best quality_score first

        original_joints = env.get_joint_positions()
        env._apply_joint_positions(baseline.joint_positions_rad)
        baseline_image = env.capture_wrist_camera().rgb
        baseline_image_match = combined_similarity(baseline_image, target_image)
        env._apply_joint_positions(original_joints)

        # Extension: same pool, ranked by image match to the target instead.
        scored = evaluate_candidates(env, pool, object_center, target_image, config, score_fn=combined_similarity)
        if not scored:
            raise RuntimeError("No reachable candidates scored for the extension pick.")
        extension = scored[0]

        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(baseline_image).save(args.output.parent / "baseline_pick.png")
        Image.fromarray(extension.image).save(args.output.parent / "extension_pick.png")

        comparison = {
            "candidates_in_pool": len(pool),
            "candidates_reachable": len(report.reachable),
            "baseline_arm_mechanics_pick": {
                "index": baseline.viewpoint.index,
                "azimuth_deg": baseline.viewpoint.azimuth_deg,
                "elevation_deg": baseline.viewpoint.elevation_deg,
                "quality_score_arm_mechanics": baseline.quality_score,
                "image_match_to_target": baseline_image_match,
            },
            "extension_image_match_pick": {
                "index": extension.viewpoint.index,
                "azimuth_deg": extension.viewpoint.azimuth_deg,
                "elevation_deg": extension.viewpoint.elevation_deg,
                "image_match_to_target": extension.similarity,
            },
            "same_viewpoint_chosen": baseline.viewpoint.index == extension.viewpoint.index,
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(comparison, handle, indent=2)

        print(
            f"\nBaseline pick (arm mechanics) : index={baseline.viewpoint.index}, "
            f"az={baseline.viewpoint.azimuth_deg:.1f} deg, el={baseline.viewpoint.elevation_deg:.1f} deg, "
            f"quality_score={baseline.quality_score:.3f}, image_match={baseline_image_match:.3f}"
        )
        print(
            f"Extension pick (image match)  : index={extension.viewpoint.index}, "
            f"az={extension.viewpoint.azimuth_deg:.1f} deg, el={extension.viewpoint.elevation_deg:.1f} deg, "
            f"image_match={extension.similarity:.3f}"
        )
        print(f"Same viewpoint chosen by both: {comparison['same_viewpoint_chosen']}")
        print(f"\nSaved comparison to: {args.output}")
        print(f"Saved baseline_pick.png / extension_pick.png next to it.")
    finally:
        env.physics.disconnect()


if __name__ == "__main__":
    main()
