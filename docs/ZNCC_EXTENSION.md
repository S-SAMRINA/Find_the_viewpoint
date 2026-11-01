# Next-Best-View + Motion Planning Extension (ZNCC + color-MAE)

An image-based ranking stage on top of the PyBullet reachability filter (`sample/viewpoint_reachability.py`). The filter checks
whether the arm can **reach** a candidate camera pose (IK, joint limits, collisions,
line of sight) and ranks reachable poses only by **arm mechanics** (joint comfort,
clearance, travel). It never looks at the camera image.

This extension picks views by what the camera actually **sees**:

| Script (`sample/`) | What it does |
|---|---|
| `next_best_view_3stage.py` | Renders each reachable candidate and scores it against the target with **ZNCC + color-MAE**, in 3 narrowing stages: coarse hemisphere search → local refinement → fine geometric alignment |
| `next_best_view_sequence.py` | Plans a **route of several views** (default 3): best match first, then views that are also different in viewing angle (match + diversity). Plans a collision-checked joint-space path for every hop (direct interpolation, else up to 200 random detour waypoints). CPU only, no CuRobo/GPU |
| `visualize_sequence_route.py` | Plots the sampling hemisphere, all scored candidates and the chosen route |
| `compare_baseline_vs_extension.py` | Runs the arm-mechanics ranking and the image-match ranking on the same candidate pool, side by side |
| `tests/test_next_best_view_extension.py` (repo root) | Unit tests for the similarity metrics and route selection |

## Results

**Baseline vs. extension** (same 30-candidate pool, 15 reachable):

| | Arm-mechanics ranking (baseline) | Image-match ranking (this extension) |
|---|---|---|
| Picked viewpoint | #29, az 27.7°, el 77.7° | #7, az 242.6°, el 23.8° |
| Image match to target | 0.717 | **0.927** |

| Baseline pick | Extension pick |
|---|---|
| <img src="../results/zncc/baseline_pick.png" width="250"> | <img src="../results/zncc/extension_pick.png" width="250"> |

**3-stage search:** final view matches the target at **94.5 %**.

| Target | Final view |
|---|---|
| <img src="../results/zncc/next_best_view_3stage_target.png" width="250"> | <img src="../results/zncc/next_best_view_3stage_final.png" width="250"> |

**3-view route on the hemisphere:**

<img src="../results/zncc/next_best_view_sequence_route.png" width="600">

JSON reports: [`results/zncc/`](../results/zncc/).

## How to run

From the repository root:

```bash
python sample/next_best_view_3stage.py --headless
python sample/next_best_view_sequence.py --headless --num-views 3
python sample/visualize_sequence_route.py
python sample/compare_baseline_vs_extension.py --headless
python -m unittest tests.test_next_best_view_extension -v
```
