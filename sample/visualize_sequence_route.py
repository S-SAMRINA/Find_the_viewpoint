"""Draw the next-best-view route on its sampling hemisphere, for your supervisor.

Reads the JSON report produced by next_best_view_sequence.py and draws:

  - the sampling hemisphere shell around the object (a faint wireframe)
  - every candidate viewpoint that was scored, as a small dot on that shell
  - the chosen sequence (start -> stop 1 -> stop 2 -> ...), as bigger,
    labeled dots connected in visit order

This does NOT need PyBullet, a conda env with the simulation packages, or a
GPU -- only numpy + matplotlib.

Usage:

    python sample/visualize_sequence_route.py

By default it reads output/pybullet/next_best_view_sequence_report.json and
writes output/pybullet/next_best_view_sequence_route.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, just save a PNG
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("output/pybullet/next_best_view_sequence_report.json"),
        help="Path to the JSON report from next_best_view_sequence.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/pybullet/next_best_view_sequence_route.png"),
        help="Where to save the route picture.",
    )
    return parser


def _draw_hemisphere_shell(axes, center: np.ndarray, radius: float, elevation_min_deg: float, elevation_max_deg: float) -> None:
    """Faint wireframe of the shell the candidates were actually sampled on."""

    azimuth = np.linspace(0.0, 2.0 * np.pi, 40)
    elevation = np.radians(np.linspace(elevation_min_deg, elevation_max_deg, 16))
    azimuth_grid, elevation_grid = np.meshgrid(azimuth, elevation)

    horizontal = radius * np.cos(elevation_grid)
    x = center[0] + horizontal * np.cos(azimuth_grid)
    y = center[1] + horizontal * np.sin(azimuth_grid)
    z = center[2] + radius * np.sin(elevation_grid)

    axes.plot_wireframe(x, y, z, color="lightsteelblue", linewidth=0.4, alpha=0.5, zorder=1)


def main() -> None:
    args = build_argument_parser().parse_args()
    with open(args.report, "r", encoding="utf-8") as handle:
        report = json.load(handle)

    object_center = np.asarray(report["object_center_xyz"], dtype=float)
    start_position = np.asarray(report["start_camera_position_xyz_m"], dtype=float)
    pool = report.get("candidate_pool", [])

    figure = plt.figure(figsize=(9, 7))
    axes = figure.add_subplot(111, projection="3d")

    # The hemisphere shell all candidates were sampled on.
    if pool:
        radii = [item["radius_m"] for item in pool]
        elevations = [item["elevation_deg"] for item in pool]
        _draw_hemisphere_shell(
            axes, object_center, float(np.mean(radii)), min(elevations) - 3.0, max(elevations) + 3.0
        )

    # Every reachable candidate that was scored, as a small dot on the shell.
    if pool:
        pool_positions = np.asarray([item["position_xyz_m"] for item in pool], dtype=float)
        pool_scores = np.asarray([item["similarity"] for item in pool], dtype=float)
        scatter = axes.scatter(
            pool_positions[:, 0], pool_positions[:, 1], pool_positions[:, 2],
            c=pool_scores, cmap="viridis", s=25, alpha=0.55, zorder=2,
            label="Candidate views (reachable)",
        )
        figure.colorbar(scatter, ax=axes, shrink=0.6, pad=0.1, label="Match score")

    # Object.
    axes.scatter(*object_center, color="tab:red", s=160, marker="*", label="Object", zorder=5)

    # Only stops that actually got a completed, planned hop are real stops on the route.
    completed_hops = {hop["to_view_index"] for hop in report["hops"] if hop["path_found"]}
    stops = [entry for entry in report["sequence"] if entry["index"] in completed_hops]

    route_points = [start_position] + [np.asarray(stop["position_xyz_m"], dtype=float) for stop in stops]
    route_labels = ["Start"] + [f"Stop {stop['stop']}" for stop in stops]

    for index, (point, label) in enumerate(zip(route_points, route_labels)):
        axes.scatter(*point, color="black", edgecolor="white", s=140, zorder=6)
        axes.text(point[0], point[1], point[2] + 0.02, label, fontsize=10, weight="bold", zorder=7)
        if index > 0:
            previous = route_points[index - 1]
            axes.plot(
                [previous[0], point[0]], [previous[1], point[1]], [previous[2], point[2]],
                color="black", linewidth=2.0, zorder=6,
            )

    for stop, point in zip(stops, route_points[1:]):
        axes.text(
            point[0], point[1], point[2] - 0.03,
            f"match={stop['similarity']:.2f}",
            fontsize=8, color="dimgray", zorder=7,
        )

    axes.set_xlabel("X (m)")
    axes.set_ylabel("Y (m)")
    axes.set_zlabel("Z (m)")
    axes.set_title(
        f"Next-Best-View Sequence on the Sampling Hemisphere\n"
        f"({len(stops)}/{report['hops_total']} stops reached, {len(pool)} candidates scored)"
    )
    axes.legend(loc="upper left")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(args.output, dpi=180)
    print(f"Saved route picture to: {args.output}")


if __name__ == "__main__":
    main()
