"""Unit tests for the similarity-metric and sequence-selection logic added
in this extension. Pure math only -- no PyBullet scene needed, so these run
in a fraction of a second.

Run with:

    python -m unittest discover -s tests -v

This works two ways:
  - Standalone in this repo, if a copy of the main simulator's own sample/
    files (pybullet_tabletop_ur5e_eye_in_hand.py etc.) has been placed next
    to code/ so the extension scripts' own imports resolve.
  - After following the README's "copy code/*.py into the main simulator's
    sample/ folder" step, with this tests/ folder placed alongside that
    repo's sample/ folder -- the more common case, since then sample/ already
    has everything the extension scripts need.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _candidate in (_REPO_ROOT / "sample", _REPO_ROOT / "code"):
    if _candidate.is_dir():
        sys.path.insert(0, str(_candidate))

import numpy as np

from next_best_view_3stage import color_mae_score, combined_similarity, zncc_score  # noqa: E402
from next_best_view_sequence import ScoredView, _angular_separation_deg, select_diverse_sequence  # noqa: E402
from viewpoint_reachability import ViewpointCandidate  # noqa: E402


def _make_viewpoint(index: int, azimuth_deg: float, elevation_deg: float) -> ViewpointCandidate:
    return ViewpointCandidate(
        index=index,
        position_xyz=(0.0, 0.0, 0.0),
        orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
        radius_m=0.4,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
    )


class SimilarityMetricTests(unittest.TestCase):
    def test_zncc_identical_images_is_perfect(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        self.assertAlmostEqual(zncc_score(image, image), 1.0, places=5)

    def test_color_mae_identical_images_is_one(self) -> None:
        rng = np.random.default_rng(1)
        image = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        self.assertAlmostEqual(color_mae_score(image, image), 1.0, places=5)

    def test_combined_similarity_identical_images_is_near_one(self) -> None:
        rng = np.random.default_rng(2)
        image = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        self.assertGreater(combined_similarity(image, image), 0.99)

    def test_combined_similarity_penalizes_very_different_images(self) -> None:
        black = np.zeros((32, 32, 3), dtype=np.uint8)
        white = np.full((32, 32, 3), 255, dtype=np.uint8)
        self.assertLess(combined_similarity(black, white), 0.5)


class SequenceSelectionTests(unittest.TestCase):
    def test_angular_separation_wraps_around_360(self) -> None:
        a = _make_viewpoint(0, azimuth_deg=350.0, elevation_deg=30.0)
        b = _make_viewpoint(1, azimuth_deg=10.0, elevation_deg=30.0)
        # 350 -> 10 degrees is a 20-degree gap, not 340.
        self.assertAlmostEqual(_angular_separation_deg(a, b), 20.0, places=5)

    def test_select_diverse_sequence_always_takes_best_match_first(self) -> None:
        candidates = [
            ScoredView(_make_viewpoint(0, 0.0, 30.0), [], similarity=0.5, image=None),
            ScoredView(_make_viewpoint(1, 10.0, 30.0), [], similarity=0.95, image=None),
            ScoredView(_make_viewpoint(2, 180.0, 30.0), [], similarity=0.4, image=None),
        ]
        selected = select_diverse_sequence(candidates, num_views=2)
        self.assertEqual(selected[0].viewpoint.index, 1)

    def test_select_diverse_sequence_prefers_spread_out_second_pick(self) -> None:
        # Two near-duplicates of the best match, and one far-away, weaker match.
        candidates = [
            ScoredView(_make_viewpoint(0, 0.0, 30.0), [], similarity=0.95, image=None),
            ScoredView(_make_viewpoint(1, 5.0, 30.0), [], similarity=0.90, image=None),
            ScoredView(_make_viewpoint(2, 170.0, 30.0), [], similarity=0.70, image=None),
        ]
        selected = select_diverse_sequence(candidates, num_views=2, diversity_weight=0.6)
        self.assertEqual(selected[1].viewpoint.index, 2)


if __name__ == "__main__":
    unittest.main()
