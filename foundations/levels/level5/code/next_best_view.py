import numpy as np

features = np.load("level2/features.npy")
sim = np.load("level3/similarity_matrix.npy")
poses = np.load("view_space/viewpoints_6dof.npy")

scores = np.mean(sim, axis=1)

best_view = np.argmax(scores)

# normalize similarity
scores = (scores - scores.min()) / (scores.max() - scores.min())

selected = [best_view]

best_nbv = None
best_score = -1

for i in range(len(features)):

    if i in selected:
        continue

    s = selected[0]

    feature_dist = np.linalg.norm(
        features[i] - features[s]
    )

    pose_dist = np.linalg.norm(
        poses[i][:3] - poses[s][:3]
    )

    info_gain = 1 - np.mean(sim[i])

    final_score = (
        0.5 * scores[i]
        + 0.3 * pose_dist
        + 0.2 * info_gain
    )

    if final_score > best_score:
        best_score = final_score
        best_nbv = i

print(f"Current Best View: {best_view}")
print(f"Next Best View: {best_nbv}")
print(f"NBV Score: {best_score:.4f}")