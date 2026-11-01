# Level 4 — Defining 6-DoF Viewpoints

Describing actual camera poses in 3D space with absolute translation *and* orientation,
rather than just a 3D point on a sphere.

## What this level does

Levels 1–3 treated a "viewpoint" as just a 3D position (a point to place the camera at,
always looking at the object center). Level 4 upgrades that to a full **6-DoF pose**:
position (x, y, z) *plus* orientation (roll, pitch, yaw). This is the representation the
robot side actually needs — a real camera pose, not just a point in space.

`generate_6dof_views.py` samples 100 candidate poses the same way as Level 2 (Fibonacci
golden-angle sphere sampling for position), then adds randomized roll/pitch/yaw within
realistic bounds to each one.

## Code (`code/`)

| File | Role |
|---|---|
| `generate_6dof_views.py` | Generates 100 candidate 6-DoF poses (Fibonacci-sphere position + randomized roll/pitch/yaw) and saves them to `view_space/viewpoints_6dof.npy` |

## Dataset (`dataset/`)

| File | Role |
|---|---|
| `viewpoints_6dof.npy` | 100 × 6 array of candidate poses: columns are `[x, y, z, roll, pitch, yaw]` |

## How to run

```bash
mkdir -p view_space
python3 code/generate_6dof_views.py   # -> view_space/viewpoints_6dof.npy
```

This output feeds directly into Level 5 (next-best-view selection).
