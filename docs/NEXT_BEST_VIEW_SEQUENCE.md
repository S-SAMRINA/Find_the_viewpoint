# Next-Best-View Sequence + Path Planning (Steps 3 & 4)

`sample/next_best_view_sequence.py` builds on `next_best_view_3stage.py` (imports
it directly) and adds the two pieces that weren't built yet:

## Step 3 — a sequence of views, not just one

Instead of finding one best view, it:

1. Scores one shared pool of candidates (default 40) against the target image.
2. Picks a small route (default 3 stops): the best match first, then more
   stops chosen to also be usefully *different* in viewing angle from the
   ones already picked — the same target-match + diversity idea as the
   project's own Level 5 next-best-view scoring, just applied on top of the
   image-similarity-scored, reachability-filtered pool.
3. Refines each picked stop with the same local-refinement / fine-alignment
   stages as `next_best_view_3stage.py`.
4. Orders the stops into a sensible route (always move to whichever remaining
   stop is closest in joint space next, instead of jumping around).

## Step 4 — real path planning between each stop

For every hop (current pose -> stop 1 -> stop 2 -> ...), it plans and
validates an actual collision-checked path, not just individual reachable
endpoints:

1. Try the direct straight line in joint space first (densely sub-sampled,
   checked with this repo's own `validate_joint_trajectory` — the same
   validator already used elsewhere to double-check CuRobo's paths).
2. If that's blocked, try randomized single-waypoint detours (up to 200 by
   default), each re-validated on both halves, and keep the first clean one.

**No GPU / CuRobo anywhere in this script.** Everything runs on PyBullet's own
CPU collision checker, so it works on a laptop with no special setup.

## Run it

```bash
python sample/next_best_view_sequence.py --headless --num-views 3
```

Useful options: `--num-views`, `--coarse-count`, `--refine-count`,
`--fine-count`, `--target-image`, `--diversity-weight`, `--clearance-m`. Run
`python sample/next_best_view_sequence.py --help` for all of them.

## Output

- `output/pybullet/next_best_view_sequence_report.json` — the full route
  (each stop's angle/score/joint positions) and every hop's planning result
  (method used, waypoint count, or why it was blocked).
- `output/pybullet/next_best_view_sequence_stopN.png` — the wrist-camera image
  actually seen at each stop in the route.

If a hop can't be planned within budget, the script stops the route there and
says so in both the printed output and the JSON — it never silently pretends
a blocked hop succeeded.
