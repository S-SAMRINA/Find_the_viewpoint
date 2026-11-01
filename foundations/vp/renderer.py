from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .core import ensure_dir


class Open3DRenderer:
    def __init__(
        self,
        mesh_path: Path,
        width: int = 640,
        height: int = 480,
        visible: bool = False,
        zoom: float = 0.7,
    ) -> None:
        self.mesh_path = Path(mesh_path)
        self.width = width
        self.height = height
        self.visible = visible
        self.zoom = zoom

        self.mesh = o3d.io.read_triangle_mesh(str(self.mesh_path))
        if self.mesh.is_empty():
            raise FileNotFoundError(f"Failed to load mesh: {self.mesh_path}")
        self.mesh.compute_vertex_normals()
        self.center = self.mesh.get_axis_aligned_bounding_box().get_center()

        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(width=width, height=height, visible=visible)
        self.vis.add_geometry(self.mesh)
        self.ctr = self.vis.get_view_control()
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self) -> None:
        self.vis.destroy_window()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def configure_view(
        self,
        position: np.ndarray,
        lookat: np.ndarray | None = None,
        up: np.ndarray | None = None,
        zoom: float | None = None,
    ) -> None:
        lookat = self.center if lookat is None else np.asarray(lookat, dtype=float)
        up = np.array([0.0, 0.0, 1.0], dtype=float) if up is None else np.asarray(up, dtype=float)
        position = np.asarray(position, dtype=float)

        front = position - lookat
        norm = np.linalg.norm(front)
        if norm < 1e-8:
            raise ValueError("Camera position must differ from look-at point.")
        front = front / norm

        self.ctr.set_lookat(lookat.tolist())
        self.ctr.set_up(up.tolist())
        self.ctr.set_front(front.tolist())
        self.ctr.set_zoom(self.zoom if zoom is None else zoom)
        self.vis.poll_events()
        self.vis.update_renderer()

    def render_position(
        self,
        position: np.ndarray,
        output_path: Path | None = None,
        lookat: np.ndarray | None = None,
        up: np.ndarray | None = None,
        zoom: float | None = None,
    ) -> np.ndarray:
        self.configure_view(position=position, lookat=lookat, up=up, zoom=zoom)
        image = self.vis.capture_screen_float_buffer(do_render=True)
        image = (np.asarray(image) * 255).astype(np.uint8)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if output_path is not None:
            ensure_dir(output_path.parent)
            cv2.imwrite(str(output_path), image_bgr)

        return image_bgr

    def render_positions(
        self,
        positions: np.ndarray,
        output_dir: Path,
        prefix: str = "view",
    ) -> list[Path]:
        output_dir = ensure_dir(Path(output_dir))
        saved_paths = []
        for index, position in enumerate(np.asarray(positions, dtype=float)):
            output_path = output_dir / f"{prefix}_{index}.png"
            self.render_position(position=position, output_path=output_path)
            saved_paths.append(output_path)
        return saved_paths
