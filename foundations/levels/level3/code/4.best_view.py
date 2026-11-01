import numpy as np

sim = np.load("level3/similarity_matrix.npy")

scores = np.mean(sim, axis=1)
best = np.argmax(scores)

print("Best view index:", best)
print("Score:", scores[best])