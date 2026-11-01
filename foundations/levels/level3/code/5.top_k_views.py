import numpy as np

sim = np.load("level3/similarity_matrix.npy")

# score = how similar a view is to ALL others
scores = np.mean(sim, axis=1)

# Top K views
K = 10
top_k = np.argsort(scores)[-K:][::-1]

print("Top-K best views:")
for i, v in enumerate(top_k):
    print(f"{i+1}. View {v} | Score: {scores[v]:.4f}")