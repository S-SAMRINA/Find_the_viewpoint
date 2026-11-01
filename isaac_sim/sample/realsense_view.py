import argparse
from pathlib import Path

from isaacsim import SimulationApp


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Open a USD scene in Isaac Sim and view the live wrist-camera feed."
    )
    parser.add_argument(
        "--scene-usd",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "output" / "tabletop_ur5e_world.usda",
        help="Path to the USD scene that contains the UR5e wrist camera.",
    )
    parser.add_argument(
        "--camera-prim",
        type=str,
        default=None,
        help="Optional exact camera prim path. If omitted, the script auto-detects the wrist camera.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Viewport width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Viewport height in pixels.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Print all camera prims in the scene and exit.",
    )
    return parser


args = build_arg_parser().parse_args()

simulation_app = SimulationApp({"headless": False})

import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from pxr import UsdGeom


def get_stage(scene_path):
    usd_context = omni.usd.get_context()
    if not usd_context.open_stage(str(scene_path)):
        raise RuntimeError(f"Failed to open USD stage: {scene_path}")

    for _ in range(300):
        simulation_app.update()
        stage = usd_context.get_stage()
        if stage is not None:
            return stage

    raise RuntimeError(f"Timed out while loading USD stage: {scene_path}")


def find_camera_paths(stage):
    camera_paths = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            camera_paths.append(prim.GetPath().pathString)
    return camera_paths


def choose_camera(camera_paths, requested_path=None):
    if requested_path is not None:
        if requested_path in camera_paths:
            return requested_path
        raise RuntimeError(
            f"Requested camera prim was not found: {requested_path}\n"
            f"Available cameras:\n- " + "\n- ".join(camera_paths)
        )

    ranked_keywords = [
        "rgb_camera",
        "realsense",
        "d405",
        "wrist_camera_mount",
        "optical",
    ]
    penalty_keywords = [
        "depth",
        "infra",
        "l515",
        "color_camera",
    ]

    def score(path):
        lowered = path.lower()
        total = 0
        for index, keyword in enumerate(ranked_keywords):
            if keyword in lowered:
                total += 100 - index * 10
        for keyword in penalty_keywords:
            if keyword in lowered:
                total -= 80
        return total

    sorted_paths = sorted(camera_paths, key=score, reverse=True)
    return sorted_paths[0] if sorted_paths else None


def main():
    scene_path = args.scene_usd.resolve()
    if not scene_path.exists():
        raise FileNotFoundError(
            f"Scene USD not found: {scene_path}\n"
            "Export it first with: isaac-python sample/sample_world.py --save-usd output/tabletop_ur5e_world.usda"
        )

    stage = get_stage(scene_path)
    camera_paths = find_camera_paths(stage)

    if not camera_paths:
        raise RuntimeError(f"No camera prims found in scene: {scene_path}")

    print("Camera prims found:")
    for camera_path in camera_paths:
        print(f"  {camera_path}")

    if args.list_cameras:
        return

    selected_camera = choose_camera(camera_paths, args.camera_prim)
    if selected_camera is None:
        raise RuntimeError("Could not determine which camera to use.")

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("Isaac Sim did not provide an active viewport.")

    viewport.set_texture_resolution((args.width, args.height))
    viewport.camera_path = selected_camera

    print(f"\nUsing camera: {selected_camera}")
    print("Close the Isaac Sim window to exit.")

    while simulation_app.is_running():
        simulation_app.update()


try:
    main()
finally:
    simulation_app.close()
