import numpy as np

sim = np.load("level3/similarity_matrix.npy")
scores = np.mean(sim, axis=1)

best = np.argmax(scores)
top5 = np.argsort(scores)[-5:][::-1]

print("\n=== LEVEL 3 FINAL REPORT ===")
print("Best view:", best)
print("Best score:", scores[best])

print("\nTop 5 representative views:")
for v in top5:
    print(v, scores[v])