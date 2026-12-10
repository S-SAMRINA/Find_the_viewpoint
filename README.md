# Find the Viewpoint: Active-Perception Next-Best-View Planning on a UR5e

Given **one reference RGB image** of an object, move an **eye-in-hand camera on a UR5e arm** to a reachable viewpoint that reproduces that image. The project goes from simple view matching on rendered meshes, through a full PyBullet simulation with reachability checks and motion planning, to a **run on the physical UR5e**.

Lab course project (Humanoid Robots Lab), **University of Bonn**, M.Sc. Robotics, summer semester 2026.

## Results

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

### The search in action (simulation, DINOv3 + SIFT)

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/active-perception/trajectory-visualization.gif" width="100%" /><br/><b>Dog</b> · score 0.970 · 17 views</td>
<td align="center" width="33%"><img src="docs/images/active-perception/beer-trajectory-visualization.gif" width="100%" /><br/><b>Christmas Bear</b> · score 0.963 · 30 views</td>
<td align="center" width="33%"><img src="docs/images/active-perception/drill-trajectory-visualization.gif" width="100%" /><br/><b>Power Drill</b> · score 0.972 · 10 views</td>
</tr>
</table>

**DINOv3 + SIFT search details**

| Metric | Dog | Christmas Bear | Power Drill |
|---|---|---|---|
| Camera travel | 302.6 cm | 333.3 cm | 285.5 cm |
| PSNR / SSIM vs. target | 18.51 dB / 0.895 | 18.50 dB / 0.796 | 15.47 dB / 0.858 |
| DINO / SIFT inliers | 149/154 · 233/255 | 98/117 · 1,385/1,415 | 81/89 · 282/295 |

**Real robot** (UR5e + wrist RealSense, ROS 2, cereal carton, DINOv3 + SIFT):

| Final score | Captures | Runtime | Position error | Rotation error |
|---|---|---|---|---|
| **0.968** | 13 | 340.8 s | **37.9 mm** | **5.7°** |

**Takeaways**
- **DINOv3 + SIFT** gives the highest and most consistent scores and **stops by itself** once the view is good enough (10–30 captures). It is slow because the robot moves to every view it scores.
- **CLIP** and **ORB + RANSAC** score candidates without moving the robot, so they finish **10× faster** (6–13 s). CLIP works on low-texture objects; ORB needs texture but has no learned model.
- **Image-based ranking matters**: on the same candidate pool, ranking by ZNCC image match picked a view with **0.927** match, while ranking only by arm mechanics picked one with 0.717.
- **A high score is not the same as a small pose error**: the Dog reaches 0.970 but its camera is 7.2 cm from the target pose, so pose accuracy is measured separately.
- DINOv3 + SIFT was taken to the real robot because its adaptive stopping suits a setting where the number of needed views is unknown.

---

## Pipeline

```
target image ──► sample candidate camera poses on a hemisphere around the object
                 │
                 ▼
                 IK + joint limits + collision + line-of-sight check   (PyBullet or CuRobo)
                 │
                 ▼
                 capture / render the wrist-camera image ──► score vs. target
                 │                                            (DINOv3+SIFT · CLIP · ORB+RANSAC · ZNCC)
                 ▼
                 keep the best view, refine around it, stop when good enough
                 │
                 ▼
                 collision-checked motion to the final view(s)
```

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
