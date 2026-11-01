# Level 2 — Spatial Clustering / 100-View Uniform Sampling

Distributing viewpoints uniformly using Fibonacci spherical math, then clustering the
resulting geometric positions.

## What this level does

1. **Fibonacci golden-angle sampling** — places 100 camera positions on a sphere around
   the object using the golden angle, so coverage is even in every direction (no clumping
   at the poles, unlike naive lat/long sampling).
2. **Validation** — `check_views.py` loads the saved positions back and sanity-checks
   their shape/count.
3. **Spatial K-Means clustering** — groups the 100 viewpoints into `K=4` clusters based on
   their direction on the sphere (not distance from origin), so viewpoints that look at the
   object from a similar angle end up in the same group.

This makes the 100-view space easier to explore later (Level 3 onward) — instead of
comparing every view to every other view, you can reason at the cluster level.

## Code (`code/`)

| File | Role |
|---|---|
| `generate_100_views.py` | Generates 100 evenly-spaced viewpoints on a unit sphere via Fibonacci/golden-angle sampling, saves to `view_space/100.txt` |
| `check_views.py` | Loads `view_space/100.txt` and prints its shape and first few rows, to confirm generation worked |
| `level2.py` | Normalizes the 100 viewpoint directions and runs K-Means (`K=4`) to spatially cluster them; saves cluster labels to `clusters/labels.txt` |

## Dataset (`dataset/`)

| File | Role |
|---|---|
| `100.txt` | The 100 generated camera positions (x, y, z per line), evenly spread over the sphere |

## How to run

```bash
mkdir -p view_space
cp dataset/100.txt view_space/100.txt   # or regenerate it fresh:
python3 code/generate_100_views.py      # writes view_space/100.txt
python3 code/check_views.py             # sanity check
python3 code/level2.py                  # K-Means clustering -> clusters/labels.txt
```
