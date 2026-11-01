"""CLI entry point for unknown-object RGB localization from real observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import math

from .runtime import file_digest, require_pose_close


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Find the target visible-surface aim point from calibrated real RGB captures; "
            "no object mesh, class, pose, dimensions, or depth are required."
        )
    )
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--target-image", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--feature-max-image-size", type=int, default=448)
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--ambiguity-margin", type=float, default=0.03)
    parser.add_argument("--mask-backend", choices=("sam", "flat"), default="sam")
    args = parser.parse_args(argv)

    from sample.dinov3_feature_matching import DINOv3FeatureExtractor
    from sample.rgb_object_localization import (
        load_rgb_observations,
        localize_rgb_observations,
    )
    from sample.target_guided_similarity import prepare_target_image

    started = time.perf_counter()
    manifest = json.loads(args.observations.read_text())
    records = manifest.get("observations", [])
    if len(records) < 2 or any("base_reference" not in item for item in records):
        raise ValueError("collect at least two new captures with base-pose provenance")
    base_reference = records[0]["base_reference"]
    for record in records:
        other = record["base_reference"]
        if any(other[k] != base_reference[k] for k in ("frame", "child_frame")):
            raise ValueError("odometry frames changed during survey")
        require_pose_close(other["odom_from_base"], base_reference["odom_from_base"],
                           .005, math.radians(.5), "survey base pose")
    frame, observations = load_rgb_observations(args.observations)
    from .segmentation import make_mask_provider
    mask_provider = make_mask_provider(args.mask_backend)
    if mask_provider is not None:
        for observation in observations:
            if observation.candidate_masks is None:
                observation.candidate_masks = mask_provider(observation.image)
    extractor = DINOv3FeatureExtractor(
        max_image_size=args.feature_max_image_size, upscale_small_images=True
    )
    target = prepare_target_image(args.target_image, extractor=extractor)
    report = localize_rgb_observations(
        observations,
        target.object_features,
        extractor,
        coordinate_frame=frame,
        min_similarity=args.min_similarity,
        ambiguity_margin=args.ambiguity_margin,
    )
    report.update(
        {
            "total_seconds": time.perf_counter() - started,
            "target_image": str(args.target_image.expanduser().resolve()),
            "observations_manifest": str(args.observations.expanduser().resolve()),
            "object_prior_used": False,
            "target_sha256": file_digest(args.target_image),
            "base_reference": base_reference,
            "mask_backend": args.mask_backend,
        }
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"RGB visible-surface aim point ({frame}, metres): {report['center_world_m']}")
