# Level 1 — Exact Match / Single View Estimation

Simple similarity search on discrete viewpoints using Sum of Absolute Differences (SAD).

## What this level does

1. **Asset loading** — loads the 3D mesh `obj_000020.ply` and reads 5 fixed camera
   positions from `5.txt`.
2. **Rendering** — places a virtual camera at each of the 5 positions and renders a
   snapshot of the object from that viewpoint (Open3D).
3. **Target creation** — one of those renders is saved as `rendered.png`, which is then
   treated as the "target" image to match against.
4. **Scoring** — compares each of the 5 generated views to the target using pixel-wise
   Sum of Absolute Differences, and reports the best-matching (lowest-score) view.

## Code (`code/`)

| File | Role |
|---|---|
| `render_test1.py` | Renders a single view from the first camera position in `5.txt` and saves it as `rendered.png` (this becomes the target image) |
| `generate_views5.py` | Renders all 5 fixed viewpoints from `5.txt` and saves them to `generated_views/view_0.png` … `view_4.png` |
| `level1.py` | Loads `rendered.png` and each `generated_views/view_i.png`, scores them by SAD, and prints the best-matching viewpoint index |

## Dataset (`dataset/`)

| File | Role |
|---|---|
| `5.txt` | The 5 fixed camera positions (x, y, z per line) used as the viewpoint candidates |
| `target.png` | The target image Level 1 (and later levels) match candidate renders against |
| `rendered.png` | Example render produced by `render_test1.py` |

## How to run

The 3D mesh is shared with the simulation: [`tasks/3d_models/obj_000020.ply`](../../../tasks/3d_models/).


The scripts use relative paths (`3d_models/`, `view_space/`, `generated_views/`), so run
them from a working directory laid out like the original project root:

```bash
mkdir -p 3d_models view_space
cp ../../../tasks/3d_models/obj_000020.ply 3d_models/
cp dataset/5.txt view_space/5.txt
cp dataset/rendered.png .

python3 code/render_test1.py     # renders rendered.png
python3 code/generate_views5.py  # renders generated_views/view_0..4.png
python3 code/level1.py           # scores the 5 views, prints the best match
```
