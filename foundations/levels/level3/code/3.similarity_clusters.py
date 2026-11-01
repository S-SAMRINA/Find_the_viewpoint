import numpy as np
from sklearn.cluster import KMeans

sim = np.load("level3/similarity_matrix.npy")

# cluster based on similarity behavior
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)

labels = kmeans.fit_predict(sim)

print("\nImage-based clusters:")

for i in range(k):
    idx = np.where(labels == i)[0]
    print(f"Cluster {i}: {len(idx)} views")
    print(idx[:15], "...")