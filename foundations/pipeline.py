from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vp.core import (
    VIEW_SPACE_DIR,
    artifacts_subdir,
    best_index,
    cluster_similarity_rows,
    cluster_view_directions,
    default_target_path,
    extract_feature_bundle,
    generate_6dof_samples,
    generate_fibonacci_sphere,
    generate_fixed_five_viewpoints,
    load_points_txt,
    metric_higher_is_better,
    object_mesh_path,
    pairwise_similarity_matrix,
    rank_directory_against_target,
    save_feature_bundle,
    save_points_txt,
    save_poses_npy,
    select_next_best_view,
    summarize_clusters,
    target_feature_similarities,
    target_image_metric_scores,
    top_k_indices,
)
from vp.renderer import Open3DRenderer


def print_cluster_summary(labels: np.ndarray, limit: int = 15) -> None:
    for cluster_id, indices in summarize_clusters(labels).items():
        print(f"\nCluster {cluster_id}: {len(indices)} views")
        tail = " ..." if len(indices) > limit else ""
        print(indices[:limit], tail)


def require_target_for_matching(target_path: Path, *, strict: bool) -> bool:
    target_path = Path(target_path)
    if target_path.is_file():
        return True

    message = (
        f"Target image not found: {target_path}\n"
        "Place `target.png` in the repo root or pass `--target /path/to/image.png`."
    )
    if strict:
        raise FileNotFoundError(message)

    print(message)
    print("Skipping target matching.")
    return False


def ensure_step3_artifacts(image_dir: Path, feature_bundle: Path, similarity_matrix: Path, rebuild: bool) -> None:
    if rebuild or not Path(feature_bundle).exists():
        names, features = extract_feature_bundle(image_dir)
        save_feature_bundle(feature_bundle, names, features)
        print(f"Saved features: {feature_bundle} {features.shape}")

    if rebuild or not Path(similarity_matrix).exists():
        similarity = pairwise_similarity_matrix(feature_bundle)
        Path(similarity_matrix).parent.mkdir(parents=True, exist_ok=True)
        np.save(similarity_matrix, similarity)
        print(f"Saved similarity matrix: {similarity_matrix} {similarity.shape}")


def get_step3_target_scores(args: argparse.Namespace) -> tuple[list[str], np.ndarray, str, bool]:
    require_target_for_matching(args.target, strict=True)
    if args.target_score == "feature":
        names, scores = target_feature_similarities(args.target, args.feature_bundle)
        return names, scores, "Feature similarity", True

    names, scores = target_image_metric_scores(args.target, args.image_dir, metric=args.target_score)
    return names, scores, "ZNCC", metric_higher_is_better(args.target_score)


def cmd_step1(args: argparse.Namespace) -> None:
    if args.regenerate:
        save_points_txt(args.view_file, generate_fixed_five_viewpoints())
        print(f"Saved canonical 5-view file: {args.view_file}")

    if args.mode in {"all", "render"}:
        points = load_points_txt(args.view_file)
        with Open3DRenderer(
            mesh_path=object_mesh_path(args.object),
            width=args.width,
            height=args.height,
            visible=args.visible,
        ) as renderer:
            saved = renderer.render_positions(points, args.output_dir)
        print(f"Rendered {len(saved)} images to {args.output_dir}")

    if args.mode in {"all", "match"}:
        if not require_target_for_matching(args.target, strict=(args.mode == "match")):
            return
        ranked = rank_directory_against_target(args.target, args.output_dir, rank_by=args.rank_by)
        if not ranked:
            raise RuntimeError(f"No candidate images were found in {args.output_dir}")
        direction = "lower is better" if args.rank_by in {"normalized_mae", "raw_sad"} else "higher is better"
        print(f"Top exact-match candidates ranked by {args.rank_by} ({direction}):")
        for item in ranked[:5]:
            print(
                f"{item['path'].name}: "
                f"NMAE={item['normalized_mae']:.4f} "
                f"({100.0 * item['normalized_mae']:.2f}%), "
                f"SSIM={item['ssim']:.4f}, "
                f"ZNCC={item['zncc']:.4f}, "
                f"Raw SAD={item['raw_sad']:.0f}"
            )
        best = ranked[0]
        print(f"\nBEST VIEWPOINT IS: {best['path'].name}")
        print(f"Ranking metric ({args.rank_by}): {best[args.rank_by]:.4f}" if args.rank_by != "raw_sad" else f"Ranking metric ({args.rank_by}): {best[args.rank_by]:.0f}")
        print(f"Normalized MAE: {best['normalized_mae']:.4f} ({100.0 * best['normalized_mae']:.2f}%)")
        print(f"SSIM: {best['ssim']:.4f}")
        print(f"ZNCC: {best['zncc']:.4f}")
        print(f"Raw SAD: {best['raw_sad']:.0f}")


def cmd_debug_render(args: argparse.Namespace) -> None:
    points = load_points_txt(args.view_file)
    if args.index < 0 or args.index >= len(points):
        raise IndexError(f"View index {args.index} is out of range for {len(points)} views.")
    with Open3DRenderer(
        mesh_path=object_mesh_path(args.object),
        width=args.width,
        height=args.height,
        visible=args.visible,
    ) as renderer:
        renderer.render_position(points[args.index], output_path=args.output)
    print(f"Saved debug render to {args.output}")


def cmd_step2(args: argparse.Namespace) -> None:
    if args.mode in {"all", "generate"}:
        points = generate_fibonacci_sphere(count=args.count, radius=args.radius)
        save_points_txt(args.view_file, points)
        print(f"Generated {len(points)} viewpoints at {args.view_file}")

        if args.render:
            with Open3DRenderer(
                mesh_path=object_mesh_path(args.object),
                visible=args.visible,
            ) as renderer:
                renderer.render_positions(points, args.render_dir)
            print(f"Rendered {len(points)} images to {args.render_dir}")

    if args.mode in {"all", "check"}:
        points = load_points_txt(args.view_file)
        norms = np.linalg.norm(points, axis=1)
        print("Shape:", points.shape)
        print("Total rows:", len(points))
        print("First 5 rows:\n", points[:5])
        print("Norm range:", float(norms.min()), "to", float(norms.max()))

    if args.mode in {"all", "cluster"}:
        points = load_points_txt(args.view_file)
        labels = cluster_view_directions(points, k=args.clusters)
        Path(args.cluster_output).parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.cluster_output, labels, fmt="%d")
        print(f"Saved labels to {args.cluster_output}")
        print_cluster_summary(labels, limit=20)


def cmd_step3(args: argparse.Namespace) -> None:
    needs_feature_artifacts = (
        args.rebuild
        or args.mode in {"all", "cluster", "inspect"}
        or args.target_score == "feature"
    )
    if needs_feature_artifacts:
        ensure_step3_artifacts(args.image_dir, args.feature_bundle, args.similarity_matrix, args.rebuild)

    if args.mode in {"all", "best", "topk", "report"}:
        names, similarities, score_label, higher_is_better = get_step3_target_scores(args)

    if args.mode == "best":
        best = best_index(similarities, higher_is_better=higher_is_better)
        print(f"Best target-matching view: {names[best]}")
        print(f"{score_label}: {float(similarities[best]):.4f}")
        return

    if args.mode == "topk":
        indices = top_k_indices(similarities, k=args.top_k, higher_is_better=higher_is_better)
        print(f"Top-K best views ranked by {score_label}:")
        for rank, index in enumerate(indices, start=1):
            print(f"{rank}. {names[index]} | {score_label}: {float(similarities[index]):.4f}")
        return

    if args.mode == "cluster":
        similarity = np.load(args.similarity_matrix)
        labels = cluster_similarity_rows(similarity, k=args.clusters)
        Path(args.cluster_output).parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.cluster_output, labels, fmt="%d")
        print(f"Saved labels to {args.cluster_output}")
        print_cluster_summary(labels)
        return

    if args.mode == "inspect":
        similarity = np.load(args.similarity_matrix)
        print("Shape:", similarity.shape)
        print("\nFirst 5x5 block:")
        print(similarity[:5, :5])
        print("\nMin similarity:", float(similarity.min()))
        print("Max similarity:", float(similarity.max()))
        print("Mean similarity:", float(similarity.mean()))
        return

    best = best_index(similarities, higher_is_better=higher_is_better)
    top = top_k_indices(similarities, k=args.top_k, higher_is_better=higher_is_better)
    print("\n=== LEVEL 3 REPORT ===")
    print("Target scoring mode:", score_label)
    print("Best target-matching view:", names[best])
    print(f"Best {score_label}:", float(similarities[best]))
    if needs_feature_artifacts:
        similarity = np.load(args.similarity_matrix)
        print("Pairwise feature similarity mean:", float(similarity.mean()))
    print(f"\nTop {len(top)} target-matching views:")
    for index in top:
        print(f"{names[index]} | {score_label}: {float(similarities[index]):.4f}")


def cmd_step4(args: argparse.Namespace) -> None:
    poses = generate_6dof_samples(
        count=args.count,
        radius=args.radius,
        roll_range=(args.roll_min, args.roll_max),
        pitch_range=(args.pitch_min, args.pitch_max),
        yaw_range=(args.yaw_min, args.yaw_max),
        seed=args.seed,
    )
    save_poses_npy(args.output, poses)
    print(f"Shape: {poses.shape}")
    print("\nFirst 5 poses:\n")
    print(poses[:5])


def cmd_step5(args: argparse.Namespace) -> None:
    ensure_step3_artifacts(args.image_dir, args.feature_bundle, args.similarity_matrix, args.rebuild)
    names, target_scores = target_feature_similarities(args.target, args.feature_bundle)
    similarity = np.load(args.similarity_matrix)
    poses = np.load(args.poses)

    current_best = best_index(target_scores, higher_is_better=True)
    selected = args.selected if args.selected else [current_best]
    next_best, combined_scores = select_next_best_view(
        target_scores=target_scores,
        poses=poses,
        similarity_matrix=similarity,
        selected_indices=selected,
    )

    print(f"Current best target view: {current_best} ({names[current_best]})")
    print(f"Selected anchor views: {selected}")
    print(f"Next best view: {next_best} ({names[next_best]})")
    print(f"NBV score: {float(combined_scores[next_best]):.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified viewpoint-planning CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    step1 = subparsers.add_parser("step1", help="Render the fixed 5 views and optionally exact-match them to a target.")
    step1.add_argument("--mode", choices=["all", "render", "match"], default="render")
    step1.add_argument("--object", default="obj_000020")
    step1.add_argument("--view-file", type=Path, default=VIEW_SPACE_DIR / "5.txt")
    step1.add_argument("--output-dir", type=Path, default=artifacts_subdir("renders", "views_5"))
    step1.add_argument("--target", type=Path, default=default_target_path())
    step1.add_argument(
        "--rank-by",
        choices=["normalized_mae", "ssim", "zncc", "raw_sad"],
        default="normalized_mae",
    )
    step1.add_argument("--width", type=int, default=640)
    step1.add_argument("--height", type=int, default=480)
    step1.add_argument("--visible", action="store_true")
    step1.add_argument("--regenerate", action="store_true")
    step1.set_defaults(func=cmd_step1)

    debug_render = subparsers.add_parser("debug-render", help="Render a single viewpoint for inspection.")
    debug_render.add_argument("--object", default="obj_000020")
    debug_render.add_argument("--view-file", type=Path, default=VIEW_SPACE_DIR / "5.txt")
    debug_render.add_argument("--index", type=int, default=0)
    debug_render.add_argument(
        "--output",
        type=Path,
        default=artifacts_subdir("renders", "debug") / "render_test.png",
    )
    debug_render.add_argument("--width", type=int, default=640)
    debug_render.add_argument("--height", type=int, default=480)
    debug_render.add_argument("--visible", action="store_true")
    debug_render.set_defaults(func=cmd_debug_render)

    step2 = subparsers.add_parser("step2", help="Generate, inspect, and spatially cluster the 100-view space.")
    step2.add_argument("--mode", choices=["all", "generate", "check", "cluster"], default="all")
    step2.add_argument("--object", default="obj_000020")
    step2.add_argument("--count", type=int, default=100)
    step2.add_argument("--radius", type=float, default=1.0)
    step2.add_argument("--view-file", type=Path, default=VIEW_SPACE_DIR / "100.txt")
    step2.add_argument("--render", action="store_true")
    step2.add_argument("--render-dir", type=Path, default=artifacts_subdir("renders", "views_100"))
    step2.add_argument("--visible", action="store_true")
    step2.add_argument("--clusters", type=int, default=4)
    step2.add_argument(
        "--cluster-output",
        type=Path,
        default=artifacts_subdir("clusters") / "spatial_labels_k4.txt",
    )
    step2.set_defaults(func=cmd_step2)

    step3 = subparsers.add_parser("step3", help="Build features/similarity and report target-matching views.")
    step3.add_argument(
        "--mode",
        choices=["all", "best", "topk", "cluster", "inspect", "report"],
        default="all",
    )
    step3.add_argument("--target", type=Path, default=default_target_path())
    step3.add_argument(
        "--target-score",
        choices=["feature", "zncc"],
        default="feature",
        help="How to score each rendered view against the target image.",
    )
    step3.add_argument("--image-dir", type=Path, default=artifacts_subdir("renders", "views_100"))
    step3.add_argument(
        "--feature-bundle",
        type=Path,
        default=artifacts_subdir("features") / "views_100_sift.npz",
    )
    step3.add_argument(
        "--similarity-matrix",
        type=Path,
        default=artifacts_subdir("similarity") / "views_100_cosine.npy",
    )
    step3.add_argument("--top-k", type=int, default=10)
    step3.add_argument("--clusters", type=int, default=4)
    step3.add_argument(
        "--cluster-output",
        type=Path,
        default=artifacts_subdir("clusters") / "image_similarity_labels_k4.txt",
    )
    step3.add_argument("--rebuild", action="store_true")
    step3.set_defaults(func=cmd_step3)

    step4 = subparsers.add_parser("step4", help="Generate 6DoF viewpoint samples.")
    step4.add_argument("--count", type=int, default=100)
    step4.add_argument("--radius", type=float, default=2.0)
    step4.add_argument("--seed", type=int, default=42)
    step4.add_argument("--roll-min", type=float, default=-15.0)
    step4.add_argument("--roll-max", type=float, default=15.0)
    step4.add_argument("--pitch-min", type=float, default=-20.0)
    step4.add_argument("--pitch-max", type=float, default=20.0)
    step4.add_argument("--yaw-min", type=float, default=-180.0)
    step4.add_argument("--yaw-max", type=float, default=180.0)
    step4.add_argument("--output", type=Path, default=VIEW_SPACE_DIR / "viewpoints_6dof.npy")
    step4.set_defaults(func=cmd_step4)

    step5 = subparsers.add_parser("step5", help="Select the next-best 6DoF view.")
    step5.add_argument("--target", type=Path, default=default_target_path())
    step5.add_argument("--image-dir", type=Path, default=artifacts_subdir("renders", "views_100"))
    step5.add_argument(
        "--feature-bundle",
        type=Path,
        default=artifacts_subdir("features") / "views_100_sift.npz",
    )
    step5.add_argument(
        "--similarity-matrix",
        type=Path,
        default=artifacts_subdir("similarity") / "views_100_cosine.npy",
    )
    step5.add_argument("--poses", type=Path, default=VIEW_SPACE_DIR / "viewpoints_6dof.npy")
    step5.add_argument("--selected", type=int, nargs="*", default=None)
    step5.add_argument("--rebuild", action="store_true")
    step5.set_defaults(func=cmd_step5)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
