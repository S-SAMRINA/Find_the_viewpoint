import open3d as o3d
import numpy as np
import cv2
import os

# Load mesh
mesh = o3d.io.read_triangle_mesh("3d_models/obj_000020.ply")
mesh.compute_vertex_normals()

bbox = mesh.get_axis_aligned_bounding_box()
center = bbox.get_center()

# Load ALL viewpoints (FIXED)
points = np.loadtxt("view_space/5.txt")

os.makedirs("generated_views", exist_ok=True)

vis = o3d.visualization.Visualizer()
vis.create_window(width=640, height=480, visible=False)
vis.add_geometry(mesh)

ctr = vis.get_view_control()

for i, cam_pos in enumerate(points):

    ctr.set_lookat(center)
    ctr.set_up([0, 0, 1])

    front = cam_pos / (np.linalg.norm(cam_pos) + 1e-8)
    ctr.set_front(front)

    ctr.set_zoom(0.7)

    vis.poll_events()
    vis.update_renderer()

    img = vis.capture_screen_float_buffer(True)
    img = (np.asarray(img) * 255).astype(np.uint8)

    cv2.imwrite(
        f"generated_views/view_{i}.png",
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    )

    print("Saved view", i)

vis.destroy_window()