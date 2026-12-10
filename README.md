<p align="center"><img src="docs/images/showcase/hero.png" width="100%" alt="Find the Viewpoint: one photo in, the robot arm finds the camera view that took it" /></p>

<p align="center">
<img src="https://img.shields.io/badge/Robot-UR5e_+_RealSense_D435-6A1B9A?style=flat" />
<img src="https://img.shields.io/badge/ROS_2-Humble-8E24AA?style=flat&logo=ros&logoColor=white" />
<img src="https://img.shields.io/badge/Vision-DINOv3_·_CLIP_·_SIFT_·_ORB-AB47BC?style=flat" />
<img src="https://img.shields.io/badge/Planning-cuRobo_·_MoveIt-C2185B?style=flat" />
<img src="https://img.shields.io/badge/Sim-PyBullet_·_Isaac_Sim-E91E63?style=flat" />
</p>

<p align="center">
<b>Lab course project · Humanoid Robots Lab · University of Bonn · Summer 2026</b><br/>
<a href="#videos">Videos</a> · <a href="#real-robot-result">Real-robot result</a> · <a href="#simulation-results">Simulation results</a> · <a href="#how-it-works">How it works</a> · <a href="#getting-started">Getting started</a>
</p>

Given **one reference RGB image** of an object, move an **eye-in-hand camera on a UR5e arm** to a reachable viewpoint that reproduces that image. The project goes from simple view matching on rendered meshes, through a full PyBullet simulation with reachability checks and motion planning, to a **run on the physical UR5e**.

<img src="docs/images/showcase/stats.png" width="100%" alt="Key numbers" />

## The project in 5 steps

<img src="docs/images/showcase/pipeline.png" width="100%" alt="Pipeline: target photo, search, check, capture, score, refine" />

### 1 · Find the object first
<img src="docs/images/showcase/step1.png" width="100%" alt="Object isolation with DINOv3 clusters" />

### 2 · Search on the real robot
<img src="docs/images/showcase/step2_robot.gif" width="100%" alt="UR5e moving through candidate views" />

### 3 · Score every view
<img src="docs/images/showcase/step3.png" width="100%" alt="DINOv3 and SIFT matches between target and candidate" />

### 4 · Zoom in on the best region
<img src="docs/images/showcase/step4_refine.gif" width="100%" alt="Score improving level by level" />

### 5 · The result
<img src="docs/images/showcase/step5.png" width="100%" alt="Target vs best view for three objects" />

## Videos

### Real robot run (2× speed)

REAL_ROBOT_VIDEO_HERE

### Running the search from the terminal (4× speed)

TERMINAL_VIDEO_HERE

---

## Real-robot result

The full pipeline running on a physical **UR5e** with a wrist **RealSense D435** (ROS 2, cereal carton, DINOv3 + SIFT):

![Real-world run on the UR5e: RViz plan, robot and captured views](docs/images/real-world/real_world_run.jpg)

The target image of a cereal carton was captured by the robot at a known pose (r = 0.45 m, azimuth 330°, elevation 35°). The search started from r = 0.40 m with a threshold of 0.95. The score rose **0.880 → 0.918 → 0.967** and passed the threshold at level 2; a radial probe at +0.04 m gave the final view.

| Final score | Captures | Runtime | Position error | Rotation error |
|---|---|---|---|---|
| **0.968** | 13 | 340.8 s | **37.9 mm** | **5.7°** |

---

## Simulation results

**Simulation** (PyBullet, 640×480 wrist camera, 3 objects). Scores use each method's own scale; CLIP / ORB values are mean ± std of 3 seeded runs.

| Method | Metric | Dog | Christmas Bear | Power Drill |
|---|---|---|---|---|
| **DINOv3 + SIFT** (adaptive) | Final score | 0.970 | 0.963 | 0.972 |
| | Views captured | **17** | **30** | **10** |
| | Runtime | 155.7 s | 332.6 s | 62.0 s |
| **CLIP** (fixed 40 + 15) | Final score | 0.977 ± 0.007 | 0.903 ± 0.040 | 0.963 ± 0.028 |
| | Runtime | 9.6 ± 1.5 s | 13.3 ± 0.8 s | 9.5 ± 4.7 s |
| **ORB + RANSAC** (fixed 40 + 15) | Final score | 0.921 ± 0.004 | 0.775 ± 0.123 | 0.955 ± 0.025 |
| | Runtime | **6.0 ± 0.7 s** | **10.5 ± 2.2 s** | **7.1 ± 0.8 s** |

**Camera travel and image similarity** (from the final report; PSNR/SSIM are computed between the target and the best view)

| Method | Metric | Dog | Christmas Bear | Power Drill |
|---|---|---|---|---|
| **DINOv3 + SIFT** | Camera travel | 302.6 cm | 333.3 cm | 285.5 cm |
| | PSNR / SSIM | 18.51 dB / 0.895 | 18.50 dB / 0.796 | 15.47 dB / 0.858 |
| | DINO / SIFT inliers | 149/154 · 233/255 | 98/117 · 1,385/1,415 | 81/89 · 282/295 |
| **CLIP** | 6-view route length | 145.0 cm | 341.5 cm | 125.3 cm |
| | PSNR / SSIM | 23.63 dB / 0.945 | 15.27 dB / 0.719 | 14.28 dB / 0.831 |
| **ORB + RANSAC** | 6-view route length | 156.8 cm | 341.5 cm | 136.3 cm |
| | PSNR / SSIM | 23.49 dB / 0.944 | 15.27 dB / 0.719 | 11.19 dB / 0.779 |

**Takeaways**
- **DINOv3 + SIFT** gives the highest and most consistent scores and **stops by itself** once the view is good enough (10–30 captures). It is slow because the robot moves to every view it scores.
- **CLIP** and **ORB + RANSAC** score candidates without moving the robot, so they finish **10× faster** (6–13 s). CLIP works on low-texture objects; ORB needs texture but has no learned model.
- **Image-based ranking matters**: on the same candidate pool, ranking by ZNCC image match picked a view with **0.927** match, while ranking only by arm mechanics picked one with 0.717.
- **A high score is not the same as a small pose error**: the Dog reaches 0.970 but its camera is 7.2 cm from the target pose, so pose accuracy is measured separately.
- DINOv3 + SIFT was taken to the real robot because its adaptive stopping suits a setting where the number of needed views is unknown.

---

## How it works

### Problem
Given a target image $I^\star$ of an object with centre $c$, find the reachable camera pose whose image looks most like the target:

$$T^\star = \arg\max_{T_{WC} \in V_{\text{feasible}}} S\big(I^\star, I(T_{WC})\big)$$

$V_{\text{feasible}}$ contains only poses with an accepted IK solution and a validated, collision-free motion. Every candidate is a look-at pose on a hemisphere around the object (optical axis towards $c$, no roll; rolls of 0°, ±90° and 180° are also tried).

### One shared active-perception loop
All three methods run the same six-block loop. Three blocks are shared; the decision blocks (★) differ per method.

| Block | DINOv3 + SIFT | CLIP / ORB + RANSAC |
|---|---|---|
| Search strategy ★ | 3 hemisphere wedges (spherical triangles) | 40 Fibonacci samples |
| IK and motion validation | cuRobo IK + path, re-checked in PyBullet | PyBullet IK, limits, collision, line of sight |
| Capture and score | $S$ (DINOv3 + SIFT) | $S_{CLIP}$ / $S_{ORB}$ |
| Retain best, test stop ★ | threshold, patience, look-ahead | best per stage, fixed budget |
| Divide & conquer ★ | split the best triangle into 3 | 15 resamples near the best |
| Final refinement ★ | radial probes along the viewing ray | 6-view collision-checked route |

```
target image ──► search strategy ──► IK + motion validation ──► capture + score
                       ▲                                              │
                       │                                              ▼
              divide & conquer ◄──── continue ◄──── keep global best, test stopping
                                                                      │ stop
                                                                      ▼
                                                              final refinement
```

### Similarity scores
**DINOv3 + SIFT.** The object is masked and cropped first. $A$ is the symmetric mean of best-patch cosine similarities of DINOv3 features; $K$ = RANSAC inliers, $M$ = tentative matches:

$$G=\sqrt{\tfrac{K_D}{M_D}\min\!\big(1,\tfrac{K_D}{30}\big)},\quad H=\sqrt{\tfrac{K_S}{M_S}\min\!\big(1,\tfrac{K_S}{12}\big)},\quad D = 0.75A + 0.25G,\quad S = 0.75D + 0.25H$$

**CLIP.** Both full frames go through a frozen ViT-B/32: $S_{CLIP} = \cos(e_{target}, e_{cand})$.

**ORB + RANSAC.** Up to 500 ORB keypoints, Lowe's ratio test (0.75), RANSAC homography (5 px): $S_{ORB} = K/M$ if $M \ge 8$, else 0.

The three scores use different scales, so they rank views within a method but are not comparable across methods. $S = 0.97$ is a score threshold, not 97 % pose accuracy.

### Search and stopping
- **Adaptive triangle search (DINOv3 + SIFT):** the hemisphere (r = 0.40 m) is split into 3 wedges, giving first views at 60°, 180° and 300° azimuth and 45° elevation. Only the best region is split into 3 children per level, so at most 3 + 3d views are captured after depth d. Unreachable centroids are blended toward the triangle vertices; if a path fails, the robot returns home and replans.
- **Stopping:** stop when the best score reaches 0.97, at depth 7, or after two levels without a gain of at least 0.002. If a level drops by at most 0.030, one look-ahead level is allowed, and a worse view never replaces the best one.
- **Radial refinement:** probes move the camera along the viewing ray in 2 cm steps (k = ±1, ±2) and continue while the score improves, within 0.20–0.60 m.
- **Fibonacci search (CLIP, ORB):** 40 golden-angle candidates cover the hemisphere evenly, then 15 are resampled around the winner (fixed budget of 55). The radius scales with object size, $r=\max\big(0.35\,\text{m},\ 1.35\,h/\tan(\text{fov}_v/2)\big)$; only the Christmas Bear is widened (0.62 m). The six best views at least 15° apart are joined into one collision-checked route.

## Project stages

### 1. Foundations: matching rendered views (`foundations/`)
Viewpoint selection on the bare mesh, built step by step (Open3D rendering). Each level has its own README.

| Level | What it does |
|---|---|
| [1 · Exact match](foundations/levels/level1/) | 5 fixed views, best match by pixel-wise Sum of Absolute Differences |
| [2 · 100-view sampling](foundations/levels/level2/) | Fibonacci golden-angle sphere sampling + K-Means clustering of directions |
| [3 · Feature similarity](foundations/levels/level3/) | SIFT descriptors, cosine-similarity matrix, best / top-K views |
| [4 · 6-DoF poses](foundations/levels/level4/) | Viewpoints as full poses (position + roll / pitch / yaw) |
| [5 · Next-best view](foundations/levels/level5/) | 50 % target match + 30 % pose diversity + 20 % visual novelty |

`foundations/pipeline.py` + `foundations/vp/` combine all five levels into one CLI (`python foundations/pipeline.py step1 … step5`, see [PIPELINE_STEPS.md](foundations/PIPELINE_STEPS.md)). The C++ tasks (`tasks/task1`, `tasks/task3`) are the same view-space search and 6-DoF planning in C++ / PCL.

### 2. Isaac Sim prototype (`isaac_sim/`)
First simulation: UR5e tabletop scene, simulated RealSense view, joint control / teleop, and a reachability check in **Isaac Sim 5.1** (Docker, ROS 2 Jazzy). The project then moved to PyBullet for faster, CPU-friendly iteration. See [isaac_sim/README.md](isaac_sim/README.md).

### 3. PyBullet workcell + reachability + motion planning (`sample/`)
<img src="docs/images/pybullet-environment.png" width="420">

- `pybullet_tabletop_ur5e_eye_in_hand.py`: tabletop UR5e with a wrist RGB camera, GUI sliders, headless mode.
- `viewpoint_reachability.py`: for each candidate, aim the camera at the object, try 4 camera rolls, solve IK, and validate joint limits, camera FK error, clearance, self-collision and line of sight. Keeps the best valid IK branch.
- `curobo_reachability.py`, `curobo_motion.py`, `prepare_curobo_robot.py`: GPU **CuRobo** goal-set IK and collision-aware motion planning, with automatic fallback to PyBullet IK.
- `capture_four_views.py`: four equal-solid-angle hemisphere views with full pose metadata.

### 4. Viewpoint-search methods (`sample/`)

| Method | Files | Idea |
|---|---|---|
| **DINOv3 + SIFT**, adaptive | `active_perception_triangles.py`, `target_guided_similarity.py`, `dinov3_feature_matching.py`, `dinov3_spatial_clustering.py` | Object-masked DINOv3 patch features + RANSAC-verified SIFT matches. Searches by splitting the hemisphere into spherical triangles, refining the best one level by level (with look-ahead and recovery of unreachable points), then a radial fine alignment. Stops at a similarity threshold. |
| **CLIP** | `clip_sim.py`, `motion_planning.py` | Global CLIP (ViT-B-32) embedding, cosine similarity. 40 coarse + 15 refine candidates, then a 6-view collision-checked route. |
| **ORB + RANSAC** | `orb_sim.py`, `motion_planning.py` | ORB keypoints, ratio test, RANSAC homography; score = inlier ratio. Same search and route planning as CLIP. |
| **ZNCC + color-MAE** | `next_best_view_3stage.py`, `next_best_view_sequence.py`, `compare_baseline_vs_extension.py`, `visualize_sequence_route.py` | Ranks reachable views by pixel similarity in 3 stages (coarse → local → fine) and plans a 3-view route. See [docs/ZNCC_EXTENSION.md](docs/ZNCC_EXTENSION.md). |

| DINOv3+SIFT: coarse-to-fine refinement | DINOv3+SIFT: target vs. final view |
|---|---|
| <img src="docs/images/active-perception/coarse-to-fine-refinement.png" width="400"> | <img src="docs/images/active-perception/final-target-comparison.png" width="400"> |

| | Power Drill | Christmas Bear | Dog |
|---|---|---|---|
| Target | <img src="results/clip/power_drill/clip_sim_target.png" width="180"> | <img src="results/clip/christmas_bear/clip_sim_target.png" width="180"> | <img src="results/clip/dog_dense_textured/clip_sim_target.png" width="180"> |
| CLIP | <img src="results/clip/power_drill/clip_sim_final.png" width="180"> | <img src="results/clip/christmas_bear/clip_sim_final.png" width="180"> | <img src="results/clip/dog_dense_textured/clip_sim_final.png" width="180"> |
| ORB + RANSAC | <img src="results/orb/power_drill/orb_sim_final.png" width="180"> | <img src="results/orb/christmas_bear/orb_sim_final.png" width="180"> | <img src="results/orb/dog_dense_textured/orb_sim_final.png" width="180"> |

<img src="results/clip/power_drill/hemisphere_route.png" width="600">

*CLIP search on the Power Drill: scored candidates on the hemisphere and the planned 6-view route.*

### 5. Sim-to-real: deployment on the physical UR5e (`findvp_ros/`, `real_world/`)
The DINOv3 + SIFT search runs on the physical **UR5e** with a wrist-mounted **Intel RealSense** (RGB only) through a **ROS 2 (Humble)** package:

- `findvp_ros/capture_node.py`: moves the arm through survey poses and captures images with their measured camera poses.
- `findvp_ros/localize_cli.py` + `sample/rgb_object_localization.py`: **RGB-only object localization**. SAM proposes object masks, DINOv3 picks the one matching the reference photo, and SIFT matches across views are triangulated with the robot's forward kinematics, so no object mesh, depth or known centre is needed.
- `findvp_ros/search_node.py` + `triangle_search.py`: runs the spherical-triangle search on the robot, with **every trajectory planned in MoveIt and approved by an operator** before execution.
- `launch/`, `config/steve_real.yaml`, `urdf/steve_d415_mount.urdf.xacro`: MoveIt launch, robot config and camera-mount collision model.

Step-by-step guide: [docs/real_robot_deployment.md](docs/real_robot_deployment.md) · RGB localization: [docs/rgb_localization.md](docs/rgb_localization.md).

On the real run, motion was planned with cuRobo and executed at 1/8 speed. The hand-eye transform was solved with **Tsai–Lenz** from 17 poses (mean validation spread **3.9 mm / 0.8°**). From a robot-captured target of a cereal carton, the score rose 0.880 → 0.918 → 0.967 over two refinement levels, and a radial probe gave the final view (**0.968**). See [real_world/README.md](real_world/README.md).

---

## Advantages and limitations

| Method | Advantages | Limitations |
|---|---|---|
| **DINOv3 + SIFT** | Highest, most consistent scores; adaptive, stops when good enough | Slowest: the robot visits every view it scores |
| **CLIP** | Fast, fixed search time; works on low-texture objects | No geometric verification; a similar look is not the same as the correct pose |
| **ORB + RANSAC** | Fastest, no learned model; geometrically verified matches | Needs textured surfaces; sensitive to camera distance |

**General limitations:** one search branch can miss better alternatives, and a high visual score can hide a pose error. The simulation assumes a known object centre and camera extrinsics, a simple scene and kinematic motion. IK and collision checks are discrete, so they do not prove continuous collision freedom.

## Conclusion and future work
Inside one shared pipeline, DINOv3 + SIFT reached **0.963–0.972 with 10–30 captures**, at the cost of the longest runtime. CLIP is fast but has no geometric check, and ORB + RANSAC is the fastest but needs textured objects. On the real UR5e, DINOv3 + SIFT reached **0.968 in 13 captures**, ending 37.9 mm / 5.7° from the target pose.

**Next steps:** one-shot view planning (predict the best view directly, with fewer captures and less motion), shape completion to predict unseen viewpoints, and 3DGS / NeRF rendering to score candidate views without moving the robot.

## Repository structure

```
Find_the_Viewpoint/
├── foundations/            # Levels 1–5, combined pipeline.py + vp/, C++ prototype
├── isaac_sim/              # Isaac Sim 5.1 prototype (scene, RealSense view, teleop, reachability)
├── sample/                 # PyBullet workcell, reachability, CuRobo, RGB localization, all search methods
├── findvp_ros/             # ROS 2 package for the real robot (capture, localize, search nodes)
├── launch/ config/ urdf/   # ROS 2 launch files, robot config, camera-mount model
├── tests/                  # unit + PyBullet integration tests
├── notebooks/              # DINOv3 feature-matching walkthrough
├── tasks/                  # C++ tasks (task1, task3), view space, 3D object meshes
├── assets/steve_description/  # UR5e + wrist camera URDF and meshes
├── real_world/             # hand-eye calibration result + real-robot run results
├── results/                # CLIP / ORB / ZNCC outputs (images + JSON reports)
├── docs/                   # wiki (setup, CLI, frames, IK backends, troubleshooting), images
├── Dockerfile              # Ubuntu 24.04 + PyBullet, OpenCV, PCL, Eigen
├── Dockerfile.curobo-v1    # pinned CuRobo v0.7.8 / CUDA 12.2 image
├── package.xml, setup.py   # ROS 2 (ament_python) package files
├── requirements.txt
├── requirements-dinov3.txt
└── requirements-ros.txt
```

## Getting started

```bash
git clone https://github.com/S-SAMRINA/Find_the_Viewpoint.git
cd Find_the_Viewpoint
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

All commands run from the repo root.

```bash
# PyBullet scene and reachability
python sample/pybullet_tabletop_ur5e_eye_in_hand.py                       # GUI
python sample/pybullet_tabletop_ur5e_eye_in_hand.py --headless --plan-viewpoints

# CLIP / ORB+RANSAC search + route planning (CPU)
python sample/clip_sim.py --headless
python sample/orb_sim.py  --headless --workpiece-ply "tasks/3d_models/Power Drill.ply"

# ZNCC 3-stage search and 3-view route
python sample/next_best_view_3stage.py --headless
python sample/next_best_view_sequence.py --headless --num-views 3

# DINOv3 + SIFT adaptive search (GPU recommended)
pip install -r requirements-dinov3.txt
python sample/active_perception_triangles.py --headless --views 3 \
  --object "Power Drill" --name Drill --target-image path/to/target.png \
  --similarity-threshold 0.97 --max-refinement-depth 7

# RGB-only localization + geometric search (simulator)
python sample/active_perception_triangles.py --headless --object obj_000020 --name Dog \
  --target-image path/to/target.png --object-localization rgb --search-strategy geometric

# Foundations
python foundations/pipeline.py step1 --regenerate

# Tests
python -m unittest discover -s tests -v
```

Real robot (ROS 2 Humble): build `findvp_ros` with colcon and follow [docs/real_robot_deployment.md](docs/real_robot_deployment.md).

CuRobo needs an NVIDIA GPU and the Docker image in `Dockerfile.curobo-v1`; see [docs/wiki/CuRobo-Setup.md](docs/wiki/CuRobo-Setup.md). Every option is listed in [docs/wiki/CLI-Reference.md](docs/wiki/CLI-Reference.md).

## Demos

### Simulation runs (DINOv3 + SIFT)

Each run shows the arm searching the hemisphere around the object and refining toward the best view.

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/active-perception/trajectory-visualization.gif" width="100%" /><br/><b>Dog</b> · score 0.970 · 17 views</td>
<td align="center" width="33%"><img src="docs/images/active-perception/beer-trajectory-visualization.gif" width="100%" /><br/><b>Christmas Bear</b> · score 0.963 · 30 views</td>
<td align="center" width="33%"><img src="docs/images/active-perception/drill-trajectory-visualization.gif" width="100%" /><br/><b>Power Drill</b> · score 0.972 · 10 views</td>
</tr>
</table>

## Team

| Role | Name |
|---|---|
| Team | **Samrina Sheriff**, Rafay Aamir |
| Supervisor | Sicong Pan |

**My part (Samrina):** view sampling and clustering, SIFT feature similarity, DINOv3 feature matching, 6-DoF pose definition, next-best-view selection, and simulation in PyBullet.

Humanoid Robots Lab, University of Bonn · summer semester 2026

## References
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023, and Siméoni et al., *DINOv3*, 2025.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Lowe, *Distinctive Image Features from Scale-Invariant Keypoints* (SIFT), IJCV 2004.
- Rublee et al., *ORB: An Efficient Alternative to SIFT or SURF*, ICCV 2011.
- Fischler & Bolles, *Random Sample Consensus* (RANSAC), Comm. ACM 1981.
- Kirillov et al., *Segment Anything*, ICCV 2023.
- Sundaralingam et al., *cuRobo: Parallelized Collision-Free Robot Motion Generation*, ICRA 2023.
- Hartley & Zisserman, *Multiple View Geometry in Computer Vision* (triangulation), 2004.
- Tsai & Lenz, *A New Technique for Fully Autonomous and Efficient 3D Robotics Hand/Eye Calibration*, IEEE T-RA 1989.
- Zeng et al., *View Planning in Robot Active Vision: A Survey*, Computational Visual Media 2020.
