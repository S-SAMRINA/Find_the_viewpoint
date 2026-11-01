# inspect_similarity.py

import numpy as np

sim = np.load("level3/similarity_matrix.npy")

print("Shape:", sim.shape)

print("\nFirst 5x5 block:")
print(sim[:5, :5])

print("\nMin similarity:", sim.min())
print("Max similarity:", sim.max())
print("Mean similarity:", sim.mean())