# Level 5 — Next-Best-View Selection

Active path discovery using feature-based exploration heuristics to pinpoint the next
viewpoint to move to.

## What this level does

`next_best_view.py` combines three signals about each candidate view to decide where to
look next:

- **Target-match score** (50%) — how well the view's similarity score (from Level 3's
  similarity matrix) compares to the current best view
- **Pose diversity** (30%) — how spatially different the candidate's 6-DoF position (Level
  4) is from the already-selected view, so the next view isn't redundant
- **Visual novelty / information gain** (20%) — `1 - mean similarity` to all other views,
  rewarding views that show something not yet seen

The candidate with the highest combined score is picked as the **next-best view**.

*The refined, 3-stage version of this idea (coarse hemisphere search → local refinement →
fine geometric alignment, ZNCC + color-MAE score, on a simulated UR5e) is in
[`sample/next_best_view_3stage.py`](../../../sample/next_best_view_3stage.py).*

## Code (`code/`)

| File | Role |
|---|---|
| `next_best_view.py` | Loads Level 2's features, Level 3's similarity matrix, and Level 4's 6-DoF poses; scores every unselected candidate against the current best view; prints the next-best view and its score |

## Dataset (`dataset/`)

| File | Role |
|---|---|
| `features.npy` | SIFT feature vectors per view (from Level 2/3) |
| `similarity_matrix.npy` | Pairwise view similarity matrix (from Level 3) |
| `viewpoints_6dof.npy` | Candidate 6-DoF poses (from Level 4) |

## How to run

```bash
mkdir -p level2 level3 view_space
cp dataset/features.npy level2/features.npy
cp dataset/similarity_matrix.npy level3/similarity_matrix.npy
cp dataset/viewpoints_6dof.npy view_space/viewpoints_6dof.npy

python3 code/next_best_view.py
```
