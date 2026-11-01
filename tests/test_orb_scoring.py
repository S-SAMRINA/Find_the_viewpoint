"""Unit tests for the ORB+RANSAC scoring logic in orb_sim.py
(`compute_orb_features`, `orb_ransac_similarity`) -- the one part of this
file that is NOT shared with clip_sim.py.

These tests use REAL opencv-python (no stub -- ORB/BFMatcher/RANSAC are
exactly what's being tested) against small synthetic images built with
opencv drawing primitives, so they need no PyBullet, no GPU, and no actual
robot/workpiece assets. pybullet/pybullet_data are stubbed only so
orb_sim.py's top-level imports succeed (same approach as
test_math_helpers.py).

Run with:
    python -m pytest tests/test_orb_scoring.py -v
or, with no pytest installed:
    python tests/test_orb_scoring.py
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sample"))


def _install_stub_if_missing(module_name: str, build_stub) -> None:
    try:
        __import__(module_name)
    except ImportError:
        sys.modules[module_name] = build_stub()


def _build_stub_plain(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__getattr__ = lambda attr: 0
    return module


_install_stub_if_missing("pybullet", lambda: _build_stub_plain("pybullet"))
_install_stub_if_missing("pybullet_data", lambda: _build_stub_plain("pybullet_data"))

import orb_sim  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic test images.
# ---------------------------------------------------------------------------


def _make_textured_image(seed: int, size: int = 400) -> np.ndarray:
    """A busy image of random rectangles/circles -- plenty of corner-like
    structure for ORB to find, unlike a flat color."""

    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 40, dtype=np.uint8)
    for _ in range(30):
        x, y = rng.integers(20, size - 20, size=2)
        w, h = rng.integers(15, 60, size=2)
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), 2)
    for _ in range(15):
        x, y = rng.integers(20, size - 20, size=2)
        radius = int(rng.integers(8, 30))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.circle(image, (x, y), radius, color, -1)
    return image


def _shift_image(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderValue=(40, 40, 40))


def _flat_image(size: int = 400, color=(120, 120, 120)) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = color
    return image


# ---------------------------------------------------------------------------
# compute_orb_features
# ---------------------------------------------------------------------------


def test_compute_orb_features_finds_keypoints_on_a_textured_image():
    keypoints, descriptors = orb_sim.compute_orb_features(_make_textured_image(seed=1), n_features=500)
    assert len(keypoints) > 0
    assert descriptors is not None
    assert descriptors.shape[0] == len(keypoints)


def test_compute_orb_features_finds_little_to_nothing_on_a_flat_image():
    keypoints, descriptors = orb_sim.compute_orb_features(_flat_image(), n_features=500)
    # A perfectly flat image has no corner-like structure at all -- ORB
    # should return an empty (or near-empty) keypoint set, not fabricate
    # matches out of nothing.
    assert len(keypoints) == 0
    assert descriptors is None


# ---------------------------------------------------------------------------
# orb_ransac_similarity
# ---------------------------------------------------------------------------


def _features(image, n_features=500):
    return orb_sim.compute_orb_features(image, n_features=n_features)


def test_identical_image_scores_at_or_near_one():
    image = _make_textured_image(seed=1)
    kp_a, desc_a = _features(image)
    kp_b, desc_b = _features(image)
    score = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_b, desc_b)
    assert score > 0.9, f"expected near-1.0 for an image matched against itself, got {score}"


def test_translated_version_of_same_image_still_scores_highly():
    # A pure translation is a valid homography, so RANSAC should absorb it
    # cleanly -- this is exactly the kind of "same object, different
    # viewpoint" case the real NBV search needs to handle well.
    image = _make_textured_image(seed=1)
    shifted = _shift_image(image, dx=12, dy=-9)
    kp_a, desc_a = _features(image)
    kp_b, desc_b = _features(shifted)
    score = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_b, desc_b)
    assert score > 0.5, f"expected a high score for a shifted copy of the same image, got {score}"


def test_two_different_random_images_score_lower_than_identical():
    image_a = _make_textured_image(seed=1)
    image_b = _make_textured_image(seed=2)
    kp_a, desc_a = _features(image_a)
    kp_b, desc_b = _features(image_b)
    score_different = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_b, desc_b)

    kp_a2, desc_a2 = _features(image_a)
    score_identical = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_a2, desc_a2)

    assert score_different < score_identical


def test_two_flat_images_score_exactly_zero_no_features_to_match():
    kp_a, desc_a = _features(_flat_image(color=(100, 100, 100)))
    kp_b, desc_b = _features(_flat_image(color=(200, 200, 200)))
    score = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_b, desc_b)
    assert score == 0.0


def test_min_good_matches_gate_forces_zero_even_for_a_perfect_match():
    image = _make_textured_image(seed=1)
    kp_a, desc_a = _features(image)
    kp_b, desc_b = _features(image)
    score = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_b, desc_b, min_good_matches=1_000_000)
    assert score == 0.0


def test_similarity_is_always_clipped_to_zero_one_range():
    image_a = _make_textured_image(seed=3)
    image_b = _make_textured_image(seed=4)
    kp_a, desc_a = _features(image_a)
    kp_b, desc_b = _features(image_b)
    score = orb_sim.orb_ransac_similarity(kp_a, desc_a, kp_b, desc_b)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# OrbScoringParams -- just a plain dataclass, but evaluate_and_score expects
# these exact fields.
# ---------------------------------------------------------------------------


def test_orb_scoring_params_defaults():
    params = orb_sim.OrbScoringParams()
    assert params.n_features == 500
    assert params.ratio_thresh == 0.75
    assert params.ransac_reproj_threshold == 5.0
    assert params.min_good_matches == 8


# ---------------------------------------------------------------------------
# Allow running as a plain script (no pytest required).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_functions = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    passed, failed = 0, 0
    for test_function in test_functions:
        try:
            test_function()
            print(f"PASS  {test_function.__name__}")
            passed += 1
        except AssertionError as exc:
            print(f"FAIL  {test_function.__name__}: {exc}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {passed + failed}")
    sys.exit(1 if failed else 0)
