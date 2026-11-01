import numpy as np
import cv2
import os

img_folder = "generated_views"
images = sorted(os.listdir(img_folder))

sift = cv2.SIFT_create()
features = []

for img_name in images:
    path = os.path.join(img_folder, img_name)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    kp, des = sift.detectAndCompute(img, None)

    if des is None:
        des = np.zeros((1, 128))

    feat = np.mean(des, axis=0)
    features.append(feat)

features = np.array(features)

print("Feature shape:", features.shape)

# 🔥 IMPORTANT FIX: save inside level3 folder
os.makedirs("level3", exist_ok=True)
np.save("level3/features.npy", features)

print("Saved: level3/features.npy")