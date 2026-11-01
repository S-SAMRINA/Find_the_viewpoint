import numpy as np
from sklearn.cluster import KMeans
import os

# =========================
# Load viewpoints
# =========================
points = np.loadtxt("view_space/100.txt")  # shape: (100, 3)

print("Loaded points:", points.shape)

# =========================
# Normalize directions (important for clustering on sphere)
# =========================
norms = np.linalg.norm(points, axis=1, keepdims=True)
points_norm = points / (norms + 1e-8)

# =========================
# Clustering
# =========================
K = 4  # you can change this (3–6 is typical for Level 2)
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)

labels = kmeans.fit_predict(points_norm)

# =========================
# Save results
# =========================
os.makedirs("clusters", exist_ok=True)

np.savetxt("clusters/labels.txt", labels, fmt="%d")

print("\nCluster distribution:")
for i in range(K):
    count = np.sum(labels == i)
    print(f"Cluster {i}: {count} views")

# =========================
# Show grouped indices
# =========================
for i in range(K):
    idx = np.where(labels == i)[0]
    print(f"\nCluster {i} indices:")
    print(idx[:20], "..." if len(idx) > 20 else "")