"""
Run this script from Isaac Sim's Script Editor after opening the saved USDA scene.

What it does:
- finds the wrist-mounted RealSense camera in the currently open stage
- creates or reuses a viewport window named "Wrist Camera"
- binds that viewport to the camera so you get a live feed while the robot moves

Usage inside Isaac Sim:
1. Open your USDA scene.
2. Open Window > Script Editor.
3. Load this file and run it.
"""

import omni.usd
from omni.kit.viewport.utility import create_viewport_window, get_active_viewport_window
from pxr import UsdGeom


VIEWPORT_NAME = "Wrist Camera"
VIEWPORT_WIDTH = 640
VIEWPORT_HEIGHT = 480

# Set this to an exact prim path if you want to override auto-detection.
CAMERA_PRIM_PATH = None


def find_camera_paths(stage):
    camera_paths = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            camera_paths.append(prim.GetPath().pathString)
    return camera_paths


def choose_camera(camera_paths, requested_path=None):
    if requested_path:
        if requested_path in camera_paths:
            return requested_path
        raise RuntimeError(
            f"Requested camera prim was not found: {requested_path}\n"
            f"Available cameras:\n- " + "\n- ".join(camera_paths)
        )

    ranked_keywords = (
        "rgb_camera",
        "realsense",
        "d405",
        "wrist_camera_mount",
        "optical",
    )
    penalty_keywords = (
        "depth",
        "infra",
        "l515",
        "color_camera",
    )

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
    if not sorted_paths:
        return None
    return sorted_paths[0]


def get_or_create_viewport_window():
    window = get_active_viewport_window(window_name=VIEWPORT_NAME)
    if window is None:
        window = create_viewport_window(
            name=VIEWPORT_NAME,
            width=VIEWPORT_WIDTH,
            height=VIEWPORT_HEIGHT,
        )
    return window


def main():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open. Open your saved USDA scene in Isaac Sim first.")

    camera_paths = find_camera_paths(stage)
    if not camera_paths:
        raise RuntimeError("No camera prims were found in the open stage.")

    print("Camera prims found in stage:")
    for camera_path in camera_paths:
        print(f"  {camera_path}")

    selected_camera = choose_camera(camera_paths, CAMERA_PRIM_PATH)
    if selected_camera is None:
        raise RuntimeError("Could not determine which camera to use.")

    viewport_window = get_or_create_viewport_window()
    viewport_window.visible = True

    viewport_api = viewport_window.viewport_api
    viewport_api.set_texture_resolution((VIEWPORT_WIDTH, VIEWPORT_HEIGHT))
    viewport_api.camera_path = selected_camera

    print(f"\nViewport '{VIEWPORT_NAME}' is now showing: {selected_camera}")
    print("Move the robot or press play in Isaac Sim to see the live camera feed update.")


main()
