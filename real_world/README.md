# Real-World Deployment (UR5e + RealSense)

The DINOv3 + SIFT search was run on the physical UR5e through the ROS 2 package in [`findvp_ros/`](../findvp_ros/). How to set it up and run it: [docs/real_robot_deployment.md](../docs/real_robot_deployment.md). It was chosen over CLIP / ORB because it stops by itself, which suits a real setting where the number of needed views is unknown.

## Setup
- **Robot:** UR5e on a mobile base, driven through ROS 2 + MoveIt (`scaled_joint_trajectory_controller`, 1/8 nominal speed).
- **Camera:** Intel RealSense, eye-in-hand on the tool flange. RGB only, 640×480. Intrinsics: fx = 621.2, fy = 620.7, cx = 323.9, cy = 250.8 px.
- **Motion planning:** cuRobo planner server, with the deck and a box in front of the robot as obstacles and collision spheres around the camera.

Two simulation assumptions had to be replaced: the **object centre** is measured instead of read from the simulator, and the **camera extrinsic** is calibrated instead of assumed.

## Hand-eye calibration
Tsai–Lenz, eye-in-hand, **17 poses** → [`handeye_result.json`](handeye_result.json) (camera pose in the `tool0` frame).

| | Value |
|---|---|
| Translation | (34.8, −4.0, 65.5) mm, ‖t‖ = 74.3 mm |
| Rotation | 176.2° about ≈ tool z-axis |
| Spread vs. other hand-eye solvers | ≤ 3.3 mm / 2.3° |
| Validation spread (mean / max) | **3.9 mm / 0.8°** · 7.6 mm / 1.6° |

## Test
- **Object:** cereal carton (0.031 × 0.09 × 0.127 m).
- **Target:** captured by the robot itself at r = 0.45 m, azimuth 330°, elevation 35°, so the true target pose is known.
- **Search:** 3 initial views, base radius 0.40 m (differs from the target on purpose, so the radial stage must recover distance), threshold 0.95, max depth 4, radial step 0.02 m with 2 probes per direction.

| Stage | View | Score S | DINO | SIFT | SIFT inliers / good |
|---|---|---|---|---|---|
| Level 0 | T1 | 0.718 | 0.772 | 0.556 | 17 / 55 |
| | T2 | 0.748 | 0.762 | 0.707 | 29 / 58 |
| | **T3** | **0.880** | 0.906 | 0.801 | 100 / 156 |
| Level 1 | T3-1 | 0.771 | 0.852 | 0.530 | 25 / 89 |
| | T3-2 | 0.849 | 0.885 | 0.743 | 58 / 105 |
| | **T3-3** | **0.918** | 0.927 | 0.891 | 205 / 258 |
| Level 2 | T3-3-1 | 0.853 | 0.855 | 0.844 | 114 / 160 |
| | T3-3-2 | 0.843 | 0.897 | 0.681 | 38 / 82 |
| | **T3-3-3** | **0.967** | 0.962 | 0.982 | 797 / 826 |
| Radial | r = 0.38 m | 0.959 | 0.952 | 0.979 | 765 / 798 |
| | r = 0.36 m | 0.962 | 0.958 | 0.977 | 788 / 826 |
| | r = 0.42 m | 0.966 | 0.961 | 0.982 | 753 / 781 |
| | **r = 0.44 m** | **0.968** | 0.965 | 0.979 | 722 / 754 |

## Outcome

| Quantity | Value |
|---|---|
| Captures | 13 (9 angular + 4 radial) |
| Total time | 340.8 s (~28 s per level for feature ranking, the rest is slowed robot motion) |
| Final score | **0.968** (threshold reached at level 2) |
| Final pose error | **37.9 mm / 5.7°** (final view: r = 0.44 m, az 335.7°, el 34.3°) |
| Return-to-best camera error | 0.043 mm |

The remaining error is mostly azimuth (5.7°), which matches the size of the level-2 triangles. A deeper level would likely reduce it at the cost of more captures.
