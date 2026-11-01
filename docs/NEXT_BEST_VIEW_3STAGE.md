# Three-Stage Next-Best-View (extension)

`sample/next_best_view_3stage.py` adds the piece that isn't in this branch yet:
a smarter way to pick *which* viewpoint to move to, instead of one flat score
over every candidate.

The rest of this repo already answers "can the arm reach this pose?" via
`UR5EyeInHandPyBulletEnv.filter_reachable_viewpoints()` (IK + joint limits +
collision + line-of-sight). This script builds on top of that, unchanged, and
adds the 3-stage search described in the project slides:

1. **Coarse hemisphere search** — sample broadly around the object (default
   24 points), reachability-filter them, score cheaply (color-MAE) to find
   the right general region.
2. **Local refinement** — sample more densely in a window around the best
   coarse result (default 12 points), score with the full ZNCC + color-MAE
   metric.
3. **Fine geometric alignment** — small perturbations right around the
   refined winner (default 10 points), same precise metric, picks the final
   answer.

Every candidate at every stage goes through the same reachability filter
already used elsewhere in this repo, so nothing unreachable is ever proposed.

## Run it

```bash
python sample/next_best_view_3stage.py --headless
```

With no `--target-image`, it renders its own stand-in target from a fixed
reference viewpoint, so it runs end-to-end with no extra files needed. To
match a real photo instead:

```bash
python sample/next_best_view_3stage.py --headless --target-image path\to\photo.png
```

## Output

- `output/pybullet/next_best_view_3stage_report.json` — stage-by-stage best
  score, angles, and the final chosen joint positions.
- `output/pybullet/next_best_view_3stage_final.png` — the wrist-camera image
  from the final chosen viewpoint.
- `output/pybullet/next_best_view_3stage_target.png` — the stand-in target
  image (only saved when `--target-image` was not given).

See `python sample/next_best_view_3stage.py --help` for every option
(candidate counts per stage, workpiece/robot paths, output location).
