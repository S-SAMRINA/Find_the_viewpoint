import numpy as np

pts = np.loadtxt("view_space/100.txt")

print("Shape:", pts.shape)
print("Total rows:", len(pts))
print("First 3 rows:\n", pts[:3])