# Pipeline Steps

All commands are run from the repository root with `python3 pipeline.py <step> [options]`.

## Step 1 — Fixed 5-view rendering and exact matching

Renders the object from 5 fixed, hand-picked viewpoints and (optionally) ranks them
against a target image using pixel-level metrics.

```bash
python3 pipeline.py step1 --regenerate
python3 pipeline.py step1 --mode all --regenerate --target <target.png>
python3 pipeline.py step1 --mode match --target <target.png> --rank-by zncc
```

Metrics reported: Normalized MAE (lower better), SSIM (higher better), ZNCC (higher
better), Raw SAD (debugging only).

## Step 2 — 100-view space

Generates 100 viewpoints evenly spread over a sphere (Fibonacci sphere sampling),
optionally renders all of them, and can spatially cluster them with KMeans.

```bash
python3 pipeline.py step2 --render
python3 pipeline.py step2 --mode check      # inspect the saved viewpoint file
python3 pipeline.py step2 --mode cluster    # cluster by 3D direction
```

## Step 3 — Feature-based target matching

Extracts SIFT/ORB features from every rendered view, builds a pairwise similarity
matrix, and ranks views against the target image by feature similarity (or ZNCC).

```bash
python3 pipeline.py step3 --rebuild
python3 pipeline.py step3 --mode best  --target <target.png>
python3 pipeline.py step3 --mode topk  --target <target.png> --top-k 10
python3 pipeline.py step3 --mode inspect
python3 pipeline.py step3 --mode cluster
```

## Step 4 — 6DoF candidate viewpoints

Generates full 6DoF poses (position on a Fibonacci sphere + randomized roll/pitch/yaw)
that are later filtered/used by the robot-arm side for reachability.

```bash
python3 pipeline.py step4 --count 100
```

## Step 5 — Next-best-view selection

Combines three signals to pick the next viewpoint to move to:

- how well a candidate view already matches the target (60% weight)
- how spatially different it is from already-selected views, i.e. pose diversity (25%)
- how visually novel it is compared to already-selected views (15%)

```bash
python3 pipeline.py step5 --target <target.png>
```

This is the step whose output (a chosen viewpoint) feeds into the simulation side,
where the arm is driven to that pose.
