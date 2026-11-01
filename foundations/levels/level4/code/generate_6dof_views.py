import numpy as np
import os

N = 100

golden_angle = np.pi * (3 - np.sqrt(5))

poses = []

for i in range(N):

    y = 1 - (i/(N-1))*2
    radius = np.sqrt(1-y*y)

    theta = golden_angle*i

    x = np.cos(theta)*radius
    z = np.sin(theta)*radius

    x *= 2
    y *= 2
    z *= 2

    roll = np.random.uniform(-15,15)
    pitch = np.random.uniform(-20,20)
    yaw = np.random.uniform(-180,180)

    poses.append([
        x,
        y,
        z,
        roll,
        pitch,
        yaw
    ])

poses = np.array(poses)

os.makedirs("view_space", exist_ok=True)

np.save(
    "view_space/viewpoints_6dof.npy",
    poses
)

print("Shape:", poses.shape)
print("\nFirst 5 poses:\n")
print(poses[:5])