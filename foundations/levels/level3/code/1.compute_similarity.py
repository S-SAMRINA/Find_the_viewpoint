import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

features = np.load("level3/features.npy")

sim = cosine_similarity(features)

np.save("level3/similarity_matrix.npy", sim)

print("Similarity matrix:", sim.shape)
print("Saved: level3/similarity_matrix.npy")