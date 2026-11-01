import open3d as o3d
import numpy as np
import cv2

# ======================
# LOAD MESH
# ======================
mesh = o3d.io.read_triangle_mesh("3d_models/obj_000020.ply")
mesh.compute_vertex_normals()

# ======================
# VIEWPOINT
# ======================
points = np.loadtxt("view_space/5.txt")
cam_pos = points[0]

print("Camera position:", cam_pos)

# ======================
# VISUALIZER
# ======================
vis = o3d.visualization.Visualizer()
vis.create_window(width=640, height=480, visible=True)

vis.add_geometry(mesh)

# IMPORTANT: let Open3D initialize properly
vis.poll_events()
vis.update_renderer()

# ======================
# CAMERA PARAMETERS (SAFE WAY)
# ======================
ctr = vis.get_view_control()

# reset first (IMPORTANT FIX)
ctr.set_zoom(0.8)

# set camera using proper built-in function
parameters = ctr.convert_to_pinhole_camera_parameters()

# build simple stable extrinsic
forward = cam_pos / (np.linalg.norm(cam_pos) + 1e-8)

extrinsic = np.eye(4)
extrinsic[:3, 3] = cam_pos

parameters.extrinsic = extrinsic

ctr.convert_from_pinhole_camera_parameters(parameters)

# update again
vis.poll_events()
vis.update_renderer()

# ======================
# RENDER LOOP
# ======================
vis.run()

# ======================
# SAVE IMAGE
# ======================
img = vis.capture_screen_float_buffer(do_render=True)
img = (np.asarray(img) * 255).astype(np.uint8)

cv2.imwrite("rendered.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

print("Saved rendered.png")

vis.destroy_window()