import cv2
import numpy as np

# Load target image (from render_test or given output)
target = cv2.imread("rendered.png")

if target is None:
    print("rendered.png not found!")
    exit()

scores = []

for i in range(5):

    view = cv2.imread(f"generated_views/view_{i}.png")

    if view is None:
        print(f"view_{i}.png missing")
        continue

    view = cv2.resize(view, (target.shape[1], target.shape[0]))

    diff = cv2.absdiff(target, view)
    score = np.sum(diff)

    scores.append(score)

    print(f"View {i} score:", score)

best_view = np.argmin(scores)

print("\nBEST VIEWPOINT IS:", best_view)