from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT.parent / "tasks" / "3d_models"  # shared with the simulator
VIEW_SPACE_DIR = PROJECT_ROOT / "view_space"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def object_mesh_path(object_name: str = "obj_000020") -> Path:
    return MODEL_DIR / f"{object_name}.ply"


def default_target_path() -> Path:
    for candidate in (PROJECT_ROOT / "target.png", PROJECT_ROOT / "rendered.png"):
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "target.png"


def artifacts_subdir(*parts: str) -> Path:
    return ensure_dir(ARTIFACTS_DIR.joinpath(*parts))


def load_points_txt(path: Path) -> np.ndarray:
    path = Path(path)
    points = np.loadtxt(path, dtype=float)
    return np.atleast_2d(points)


def save_points_txt(path: Path, points: np.ndarray) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    np.savetxt(path, np.asarray(points, dtype=float), fmt="%.8f")
    return path


def load_poses_npy(path: Path) -> np.ndarray:
    return np.load(Path(path))


def save_poses_npy(path: Path, poses: np.ndarray) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    np.save(path, np.asarray(poses, dtype=float))
    return path


def list_pngs(image_dir: Path) -> list[Path]:
    image_dir = Path(image_dir)
    return sorted(path for path in image_dir.glob("*.png") if path.is_file())


def normalize_directions(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    return points / np.clip(norms, 1e-8, None)


def generate_fibonacci_sphere(count: int, radius: float = 1.0) -> np.ndarray:
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    points = []
    for i in range(count):
        z = 1.0 - (2.0 * i + 1.0) / count
        xy_radius = np.sqrt(max(0.0, 1.0 - z * z))
        theta = golden_angle * i
        x = xy_radius * np.cos(theta)
        y = xy_radius * np.sin(theta)
        points.append([radius * x, radius * y, radius * z])
    return np.asarray(points, dtype=float)


def generate_fixed_five_viewpoints(radius: float = 1.0) -> np.ndarray:
    base_points = np.array(
        [
            [-0.879024, 0.427971, 0.210138],
            [0.0, 0.0, 1.0],
            [0.810146, 0.547271, 0.210138],
            [-0.57411, -0.791353, 0.210138],
            [0.679637, -0.702805, 0.210138],
        ],
        dtype=float,
    )
    return radius * normalize_directions(base_points)


def generate_6dof_samples(
    count: int = 100,
    radius: float = 2.0,
    roll_range: tuple[float, float] = (-15.0, 15.0),
    pitch_range: tuple[float, float] = (-20.0, 20.0),
    yaw_range: tuple[float, float] = (-180.0, 180.0),
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    positions = generate_fibonacci_sphere(count=count, radius=radius)
    poses = np.zeros((count, 6), dtype=float)
    poses[:, :3] = positions
    poses[:, 3] = rng.uniform(roll_range[0], roll_range[1], size=count)
    poses[:, 4] = rng.uniform(pitch_range[0], pitch_range[1], size=count)
    poses[:, 5] = rng.uniform(yaw_range[0], yaw_range[1], size=count)
    return poses


def load_color_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def align_images(image_a: np.ndarray, image_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image_a = np.asarray(image_a)
    image_b = np.asarray(image_b)
    if image_a.shape != image_b.shape:
        image_b = cv2.resize(image_b, (image_a.shape[1], image_a.shape[0]))
    return image_a, image_b


def sum_absolute_difference(image_a: np.ndarray, image_b: np.ndarray) -> float:
    image_a, image_b = align_images(image_a, image_b)
    return float(np.sum(cv2.absdiff(image_a, image_b)))


def normalized_mae(image_a: np.ndarray, image_b: np.ndarray) -> float:
    image_a, image_b = align_images(image_a, image_b)
    diff = cv2.absdiff(image_a, image_b).astype(np.float32)
    return float(diff.mean() / 255.0)


def structural_similarity_index(image_a: np.ndarray, image_b: np.ndarray) -> float:
    image_a, image_b = align_images(image_a, image_b)
    img1 = image_a.astype(np.float64)
    img2 = image_b.astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def zncc_score(image_a: np.ndarray, image_b: np.ndarray) -> float:
    image_a, image_b = align_images(image_a, image_b)
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY).astype(np.float64)

    gray_a = gray_a - gray_a.mean()
    gray_b = gray_b - gray_b.mean()

    denom = np.linalg.norm(gray_a) * np.linalg.norm(gray_b)
    if denom < 1e-12:
        return 1.0 if np.allclose(gray_a, gray_b) else 0.0

    return float(np.clip(np.sum(gray_a * gray_b) / denom, -1.0, 1.0))


def compare_images(image_a: np.ndarray, image_b: np.ndarray) -> dict:
    raw_sad = sum_absolute_difference(image_a, image_b)
    nmae = normalized_mae(image_a, image_b)
    ssim = structural_similarity_index(image_a, image_b)
    zncc = zncc_score(image_a, image_b)
    return {
        "raw_sad": raw_sad,
        "normalized_mae": nmae,
        "ssim": ssim,
        "zncc": zncc,
    }


def metric_higher_is_better(metric: str) -> bool:
    return metric in {"ssim", "zncc", "feature"}


def rank_directory_against_target(
    target_path: Path,
    image_dir: Path,
    rank_by: str = "normalized_mae",
) -> list[dict]:
    target = load_color_image(target_path)
    results = []
    for image_path in list_pngs(image_dir):
        candidate = load_color_image(image_path)
        metrics = compare_images(target, candidate)
        results.append(
            {
                "path": image_path,
                **metrics,
            }
        )

    if rank_by == "raw_sad":
        results.sort(key=lambda item: (item["raw_sad"], item["normalized_mae"], -item["ssim"], -item["zncc"]))
    elif rank_by == "ssim":
        results.sort(key=lambda item: (-item["ssim"], item["normalized_mae"], -item["zncc"], item["raw_sad"]))
    elif rank_by == "zncc":
        results.sort(key=lambda item: (-item["zncc"], item["normalized_mae"], -item["ssim"], item["raw_sad"]))
    else:
        results.sort(key=lambda item: (item["normalized_mae"], -item["ssim"], -item["zncc"], item["raw_sad"]))
    return results


def target_image_metric_scores(
    target_path: Path,
    image_dir: Path,
    metric: str = "zncc",
) -> tuple[list[str], np.ndarray]:
    if metric not in {"normalized_mae", "ssim", "zncc", "raw_sad"}:
        raise ValueError(f"Unsupported image metric: {metric}")

    target = load_color_image(target_path)
    names = []
    scores = []
    for image_path in list_pngs(image_dir):
        candidate = load_color_image(image_path)
        metrics = compare_images(target, candidate)
        names.append(image_path.name)
        scores.append(float(metrics[metric]))

    if not scores:
        raise RuntimeError(f"No candidate images were found in {image_dir}")

    return names, np.asarray(scores, dtype=np.float32)


def compute_sift_mean_descriptor(image_gray: np.ndarray) -> np.ndarray:
    extractor, descriptor_size = create_feature_extractor()
    _, descriptors = extractor.detectAndCompute(image_gray, None)
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(descriptor_size, dtype=np.float32)
    return descriptors.mean(axis=0).astype(np.float32)


def extract_feature_bundle(image_dir: Path) -> tuple[list[str], np.ndarray]:
    names = []
    features = []
    for image_path in list_pngs(image_dir):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        names.append(image_path.name)
        features.append(compute_sift_mean_descriptor(image))
    if not features:
        raise RuntimeError(f"No readable PNG images were found in {image_dir}")
    return names, np.vstack(features).astype(np.float32)


def save_feature_bundle(path: Path, names: list[str], features: np.ndarray) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    np.savez_compressed(path, filenames=np.asarray(names), features=features.astype(np.float32))
    return path


def load_feature_bundle(path: Path) -> tuple[list[str], np.ndarray]:
    bundle = np.load(Path(path), allow_pickle=False)
    names = [str(name) for name in bundle["filenames"].tolist()]
    features = bundle["features"].astype(np.float32)
    return names, features


def target_feature_similarities(target_path: Path, bundle_path: Path) -> tuple[list[str], np.ndarray]:
    names, features = load_feature_bundle(bundle_path)
    target = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
    if target is None:
        raise FileNotFoundError(f"Could not read target image: {target_path}")
    target_feature = compute_sift_mean_descriptor(target).reshape(1, -1)
    similarities = cosine_similarity(target_feature, features)[0].astype(np.float32)
    return names, similarities


def pairwise_similarity_matrix(bundle_path: Path) -> np.ndarray:
    _, features = load_feature_bundle(bundle_path)
    return cosine_similarity(features).astype(np.float32)


def create_feature_extractor():
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(), 128
    if hasattr(cv2, "ORB_create"):
        return cv2.ORB_create(nfeatures=500), 32
    raise RuntimeError("OpenCV does not provide SIFT or ORB in this environment.")


def cluster_view_directions(points: np.ndarray, k: int = 4, seed: int = 42) -> np.ndarray:
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    return model.fit_predict(normalize_directions(points))


def cluster_similarity_rows(similarity_matrix: np.ndarray, k: int = 4, seed: int = 42) -> np.ndarray:
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    return model.fit_predict(np.asarray(similarity_matrix, dtype=float))


def summarize_clusters(labels: np.ndarray) -> dict[int, list[int]]:
    labels = np.asarray(labels, dtype=int)
    return {
        int(cluster_id): np.where(labels == cluster_id)[0].tolist()
        for cluster_id in sorted(np.unique(labels))
    }


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    lo = float(scores.min())
    hi = float(scores.max())
    if hi - lo < 1e-8:
        return np.zeros_like(scores, dtype=float)
    return (scores - lo) / (hi - lo)


def best_index(scores: np.ndarray, higher_is_better: bool = True) -> int:
    scores = np.asarray(scores, dtype=float)
    return int(np.argmax(scores) if higher_is_better else np.argmin(scores))


def top_k_indices(scores: np.ndarray, k: int = 5, higher_is_better: bool = True) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores)
    if higher_is_better:
        order = order[::-1]
    return order[:k]


def select_next_best_view(
    target_scores: np.ndarray,
    poses: np.ndarray,
    similarity_matrix: np.ndarray | None = None,
    selected_indices: list[int] | None = None,
    weight_target: float = 0.6,
    weight_pose_diversity: float = 0.25,
    weight_novelty: float = 0.15,
) -> tuple[int, np.ndarray]:
    target_scores = normalize_scores(target_scores)
    poses = np.asarray(poses, dtype=float)
    translations = poses[:, :3] if poses.ndim == 2 and poses.shape[1] >= 3 else poses
    selected_indices = list(selected_indices or [])

    if not selected_indices:
        selected_indices = [best_index(target_scores, higher_is_better=True)]

    diversity = np.zeros(len(target_scores), dtype=float)
    for index in range(len(target_scores)):
        if index in selected_indices:
            continue
        distances = np.linalg.norm(translations[index] - translations[selected_indices], axis=1)
        diversity[index] = float(np.min(distances))
    diversity = normalize_scores(diversity)

    novelty = np.ones(len(target_scores), dtype=float)
    if similarity_matrix is not None:
        similarity_matrix = np.asarray(similarity_matrix, dtype=float)
        for index in range(len(target_scores)):
            if index in selected_indices:
                novelty[index] = 0.0
                continue
            novelty[index] = 1.0 - float(np.max(similarity_matrix[index, selected_indices]))
        novelty = normalize_scores(novelty)

    combined = (
        weight_target * target_scores
        + weight_pose_diversity * diversity
        + weight_novelty * novelty
    )
    for index in selected_indices:
        combined[index] = -np.inf

    return int(np.argmax(combined)), combined
