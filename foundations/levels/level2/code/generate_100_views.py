import numpy as np
import os

N = 100

os.makedirs("view_space", exist_ok=True)

golden_angle = np.pi * (3 - np.sqrt(5))

points = []

for i in range(N):

    z = 1 - (2 * i + 1) / N
    radius = np.sqrt(1 - z*z)
    theta = golden_angle * i

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)

    points.append([x, y, z])

points = np.array(points)

np.savetxt("view_space/100.txt", points)

print("Generated 100 viewpoints.")