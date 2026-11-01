# Isaac Sim 5.1 Development Environment

> **Prototype stage.** This was the project's first simulator. Scripts are in `isaac_sim/sample/`, the exported scene in `isaac_sim/output/`, and the C++ tasks it mentions are in the repo-root `tasks/` folder. The main pipeline later moved to PyBullet (`sample/`). Run the commands below from inside `isaac_sim/`.


This repository contains a GPU-enabled Docker environment for Isaac Sim 5.1 development and for the C++ tasks in this project. The image is built from NVIDIA's `nvcr.io/nvidia/isaac-sim:5.1.0` base image and extends it with C++ tooling, ROS 2 Jazzy, computer vision libraries, point cloud libraries, and a small Python utility stack.

The main image definition is in [Dockerfile](./Dockerfile).

## What This Docker Image Contains

The container is intended to be a development shell, not a headless-only runtime. By default it opens a Bash login shell.

Included in the image:

- Isaac Sim 5.1 from NVIDIA's official base image
- ROS 2 Jazzy for Ubuntu 24.04 (Noble)
- NVIDIA GPU runtime environment variables
- Build tools: `gcc`, `g++`, `gdb`, `make`, `cmake`, `ninja`, `pkg-config`
- General utilities: `git`, `curl`, `wget`, `vim`, `nano`, `htop`, `tree`, `unzip`, `zip`
- GUI/X11 utilities: `x11-apps`, `xdg-utils`, `mesa-utils`
- Python tooling: `python3`, `python3-pip`, `python3-venv`, `python3-dev`
- C++ and vision libraries:
  - OpenCV
  - Eigen
  - PCL
  - Boost
  - FLANN
  - Ceres
  - yaml-cpp
- Extra Python packages for debugging and image analysis:
  - `numpy==1.26.4`
  - `scipy`
  - `matplotlib`
  - `pillow`
  - `scikit-image`
  - `scikit-learn`
  - `tqdm`
  - `pyyaml`

Helper commands installed in the container:

- `isaac`: starts Isaac Sim with the driver-version verification workaround used in this setup
- `isaac-python`: starts Isaac Sim's bundled Python
- `check_env`: prints GPU, compiler, OpenCV, PCL, Eigen, ROS 2, and Isaac Sim environment details

## Build The Image

Build from the repository root:

```bash
docker build -t viewpoint-isaacsim-env:5.1 .
```

If you want a completely clean rebuild:

```bash
docker build --no-cache -t viewpoint-isaacsim-env:5.1 .
```

## Run The Container

### Host Requirements

Before running the container, make sure the host has:

- NVIDIA drivers installed
- Docker installed
- NVIDIA Container Toolkit installed and working
- X11 available for GUI forwarding

Check the display value on the host:

```bash
echo $DISPLAY
```

Allow the container to connect to your X server:

```bash
xhost +SI:localuser:root
```

Start the container from the repository root:

```bash
docker run -it --rm \
  --name viewpoint-isaacsim \
  --gpus all \
  --runtime=nvidia \
  --network=host \
  --ipc=host \
  -e DISPLAY=$DISPLAY \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT=Y \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$PWD":/workspace \
  viewpoint-isaacsim-env:5.1
```

Notes:

- The repository is mounted into the container at `/workspace`.
- The container starts in `/workspace`.
- The image entrypoint is Bash, so you land in a normal development shell.
- ROS 2 is sourced automatically for the root shell via `/opt/ros/jazzy/setup.bash`.

## Start Isaac Sim

Inside the container:

```bash
isaac
```

Useful additional commands:

```bash
check_env
isaac-python
ros2 --help
```

## Tabletop UR5e Scene

The repository includes a standalone Isaac Sim scene script at [sample/sample_world.py](./sample/sample_world.py).
It builds a simple tabletop workcell using:

- the local `isaacsim_5.1.0_ur5e-main/ur5e_2f85mm/ur5e.usd` robot asset
- the Willow table that already exists inside the robot USD
- the sample object from `tasks/3d_models/obj_000020.ply` placed on the table
- a wrist-mounted RealSense D405-style camera rig attached to the robot end effector

Related helper scripts:

- [sample/realsense_view.py](./sample/realsense_view.py): opens an exported USD scene directly with Isaac Sim Python and switches the main viewport to the wrist camera
- [sample/realsense_view_in_isaacsim.py](./sample/realsense_view_in_isaacsim.py): run inside Isaac Sim Script Editor to create a live `Wrist Camera` viewport for the already-open scene
- [sample/move_ur5e_in_isaacsim.py](./sample/move_ur5e_in_isaacsim.py): run inside Isaac Sim Script Editor to move the manipulator through articulation joint targets without breaking links apart
- [sample/teleop_ur5e_in_isaacsim.py](./sample/teleop_ur5e_in_isaacsim.py): run inside Isaac Sim Script Editor to open a simple live joint-control window for the manipulator
- [sample/step4_reachability_in_isaacsim.py](./sample/step4_reachability_in_isaacsim.py): run inside Isaac Sim Script Editor to sample camera viewpoints around the target object, convert them to end-effector poses, and filter them with IK if Lula is configured for the UR5e

Run it from the repository root inside the container:

```bash
isaac-python /workspace/sample/sample_world.py
```

Optional: export the composed world to a USD file while running the scene:

```bash
isaac-python /workspace/sample/sample_world.py --save-usd /workspace/output/tabletop_ur5e_world.usda
```

Useful workpiece options:

```bash
isaac-python /workspace/sample/sample_world.py --workpiece-unit-scale 0.001
isaac-python /workspace/sample/sample_world.py --workpiece-rotation-z 90
isaac-python /workspace/sample/sample_world.py --workpiece-ply /workspace/tasks/3d_models/obj_000020.ply
```

If `isaac-python sample/sample_world.py` tries to open `/isaac-sim/sample/sample_world.py`, your container is still using an older image where the wrapper did not resolve relative paths from `/workspace`. In that case:

```bash
isaac-python /workspace/sample/sample_world.py --save-usd /workspace/output/tabletop_ur5e_world.usda
```

Then rebuild the image and recreate the container so the updated wrapper from the current [Dockerfile](./Dockerfile) is installed:

```bash
docker build -t viewpoint-isaacsim-env:5.1 .
docker run -it --rm \
  --name viewpoint-isaacsim \
  --gpus all \
  --runtime=nvidia \
  --network=host \
  --ipc=host \
  -e DISPLAY=$DISPLAY \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT=Y \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$PWD":/workspace \
  viewpoint-isaacsim-env:5.1
```

### Helper Script Workflow

Typical workflow for the tabletop scene:

1. Export the scene USD from the container:

```bash
isaac-python /workspace/sample/sample_world.py --save-usd /workspace/output/tabletop_ur5e_world.usda
```

2. Launch Isaac Sim:

```bash
isaac
```

3. In Isaac Sim, open `output/tabletop_ur5e_world.usda`.
4. Open `Window > Script Editor`.
5. Run [sample/realsense_view_in_isaacsim.py](./sample/realsense_view_in_isaacsim.py) once to create the live `Wrist Camera` viewport.
6. Run [sample/move_ur5e_in_isaacsim.py](./sample/move_ur5e_in_isaacsim.py) whenever you want to move the robot to a new pose.
7. Run [sample/teleop_ur5e_in_isaacsim.py](./sample/teleop_ur5e_in_isaacsim.py) when you want simple live manual control of each joint.
8. Run [sample/step4_reachability_in_isaacsim.py](./sample/step4_reachability_in_isaacsim.py) when you want to generate Step 4 candidate viewpoints and test IK reachability.

Notes:

- The camera viewport script only needs to be run once per scene session unless you close the `Wrist Camera` window.
- The move script can be edited and rerun repeatedly with new `JOINT_TARGETS_RAD` values.
- Joint targets in `move_ur5e_in_isaacsim.py` are in radians.
- Do not rotate individual robot links manually in the viewport if you want the articulation to remain intact.

### Script Details

#### `sample_world.py`

Purpose:

- builds the tabletop UR5e scene
- attaches the custom wrist camera under `wrist_3_link`
- hides the built-in `ur5_wrist_l515` subtree from the referenced robot asset

Run:

```bash
isaac-python /workspace/sample/sample_world.py
isaac-python /workspace/sample/sample_world.py --save-usd /workspace/output/tabletop_ur5e_world.usda
```

#### `realsense_view.py`

Purpose:

- standalone launcher for viewing the wrist camera from an exported USD without manually opening Isaac Sim first

Run:

```bash
isaac-python /workspace/sample/realsense_view.py --scene-usd /workspace/output/tabletop_ur5e_world.usda
```

Useful options:

```bash
isaac-python /workspace/sample/realsense_view.py --scene-usd /workspace/output/tabletop_ur5e_world.usda --list-cameras
isaac-python /workspace/sample/realsense_view.py --scene-usd /workspace/output/tabletop_ur5e_world.usda --camera-prim /World/Robot/ur5e/wrist_3_link/wrist_camera_mount/realsense_d405_mount/realsense_d405_optical/rgb_camera
```

#### `realsense_view_in_isaacsim.py`

Purpose:

- Script Editor utility for an already-open stage
- creates or reuses a viewport window named `Wrist Camera`
- binds that viewport to the wrist camera feed

Run inside Isaac Sim:

1. Open the USDA scene.
2. Open `Window > Script Editor`.
3. Load `sample/realsense_view_in_isaacsim.py`.
4. Click `Run`.

#### `move_ur5e_in_isaacsim.py`

Purpose:

- moves the UR5e through joint commands instead of direct link transforms
- keeps the manipulator articulated while moving

Run inside Isaac Sim:

1. Open the USDA scene.
2. Open `Window > Script Editor`.
3. Load `sample/move_ur5e_in_isaacsim.py`.
4. Edit `JOINT_TARGETS_RAD`.
5. Click `Run`.

Example:

```python
JOINT_TARGETS_RAD = {
    "shoulder_pan_joint": 0.3,
    "shoulder_lift_joint": -1.0,
    "elbow_joint": 1.4,
    "wrist_1_joint": -1.8,
    "wrist_2_joint": -1.57,
    "wrist_3_joint": 0.2,
}
```

#### `teleop_ur5e_in_isaacsim.py`

Purpose:

- opens a small Isaac Sim window with one slider per UR5e arm joint
- sends live articulation targets as you move the sliders

Run inside Isaac Sim:

1. Open the USDA scene.
2. Open `Window > Script Editor`.
3. Load `sample/teleop_ur5e_in_isaacsim.py`.
4. Click `Run`.
5. Use the `UR5e Joint Teleop` window.

#### `step4_reachability_in_isaacsim.py`

Purpose:

- Step 4 / Level 6 helper for the Isaac Sim scene
- samples candidate wrist-camera viewpoints around `/World/Scene/Workpiece`
- converts camera targets into UR5e end-effector pose targets using the current wrist-camera mount transform
- tries Lula IK filtering if a valid UR5e Lula config is available
- exports the results to `/workspace/output/step4_reachability_report.json`

Run inside Isaac Sim:

1. Open the USDA scene.
2. Open `Window > Script Editor`.
3. Load `sample/step4_reachability_in_isaacsim.py`.
4. Edit the constants at the top if needed.
5. Click `Run`.

Notes:

- If Isaac Sim does not have a usable Lula robot descriptor for this UR5e, the script still exports candidate camera and end-effector poses and prints a diagnostic explaining what is missing.
- This script implements the reachability filtering part cleanly.
- Collision-free path generation still requires a valid Lula path-planner configuration for this exact robot.
- The intended Step 4 flow is:
  1. sample camera viewpoints around the target object
  2. convert each camera pose to an end-effector pose
  3. use IK to remove unreachable candidates
  4. use a joint-space planner to move from the current joint state to the chosen IK solution
- Isaac Sim's Lula RRT docs state that the RRT implementation does not support orientation targets directly, so the reliable approach is IK first and c-space planning second:
  - https://docs.isaacsim.omniverse.nvidia.com/5.1.0/manipulators/manipulators_lula_kinematics.html
  - https://docs.isaacsim.omniverse.nvidia.com/5.1.0/manipulators/concepts/lula_rrt.html

## Dockerfile Structure

At a high level, the [Dockerfile](./Dockerfile) does the following:

1. Starts from the official Isaac Sim 5.1 base image.
2. Enables non-interactive apt installs and NVIDIA runtime environment variables.
3. Installs development tools and system libraries for C++, OpenCV, Eigen, and PCL work.
4. Installs ROS 2 Jazzy and ROS development tooling for Ubuntu 24.04.
5. Installs a small Python scientific/debugging stack with `pip`.
6. Creates helper scripts:
   - `check_env`
   - `isaac`
   - `isaac-python`
7. Overrides the base image's headless entrypoint so the container behaves like a dev shell.

## Repository Notes

Relevant directories in this repository:

- [Dockerfile](./Dockerfile): main image definition

## Common Workflow

1. Build the image.
2. Start the container with GPU and X11 enabled.
3. Run `check_env` once to verify the environment, including ROS 2.
4. Use `ros2`, `colcon`, or `rosdep` directly if you need ROS 2 tooling.
5. Launch Isaac Sim with `isaac` if you need the GUI.
6. Build or run your project code from `/workspace`.

## Tasks Layout

The task code is now organized under `tasks/`:

- `tasks/task1/`: Task 1 source and generated outputs
- `tasks/task3/`: Task 3 source and generated outputs
- `tasks/3d_models/`: shared object meshes
- `tasks/view_space/`: shared sampled view-space files

The main source files are:

- `tasks/task1/src/task1.cpp`
- `tasks/task3/src/task3.cpp`

## Task 3: 6-DoF Viewpoint And Planning

`tasks/task3/src/task3.cpp` implements Step 3 of the assignment:

- Robot: none
- Perception: given simulator
- View planning task: sample viewpoints in 6-DoF and search for the view whose rendered RGB image matches a target RGB image
- Level 4: define viewpoints in SE(3)
- Level 5: choose the next-best viewpoint with a search strategy

### Short Description

The code assumes the object mesh is known and uses a simulator-based perception pipeline to render RGB images from candidate viewpoints. Each viewpoint is defined by:

- camera distance from the object
- azimuth angle
- elevation angle
- roll angle around the optical axis

The camera always looks at the object center, so the code samples a practical object-centered subset of SE(3) rather than arbitrary free-space poses.

### What Happens In The Code

- `View` stores one candidate viewpoint, including its full `pose_6d` transform and readable parameters such as radius, azimuth, elevation, and roll.
- `Perception` loads `tasks/3d_models/*.ply`, normalizes the mesh to a unit-sized object centered at the origin, and renders RGB screenshots with `PCLVisualizer`.
- `View_Planning_Simulator` compares a rendered image against the target image.
- The image score combines:
  - normalized cross-correlation on grayscale images
  - SIFT feature matching with Lowe-ratio filtering and RANSAC inlier scoring
  - a small mean absolute color difference term on RGB images as a fallback/tie-breaker
- The current similarity formula in [tasks/task3/src/task3.cpp](./tasks/task3/src/task3.cpp) is:

```text
zncc = TM_CCOEFF_NORMED(target_gray_160x120, current_gray_160x120)

color_mae = mean(|target_rgb_160x120 - current_rgb_160x120|) / 255

sift_score = inliers_after_RANSAC / max(1, min(num_target_keypoints, num_current_keypoints))
```

If SIFT cannot produce a valid score, the fallback score is:

```text
score = 0.70 * (1 - zncc) + 0.30 * color_mae
```

Otherwise the full score is:

```text
score = 0.55 * (1 - zncc) + 0.35 * (1 - sift_score) + 0.10 * color_mae
```

Interpretation:

- lower score is better
- `0` means a near-perfect match
- `zncc` and `sift_score` are similarity terms, so they are converted into distances with `1 - (...)`
- the current exact-target check uses `score < 0.015`
- The search is coarse-to-fine:
  - Stage 0 samples a coarse hemisphere around the object
  - Stage 1 refines around the current best view
  - Stage 2 performs a smaller local refinement around the updated best view
- Results are written to:
  - `tasks/task3/results/<object>/`
  - `tasks/task3/result_images/<object>/`
- Every evaluated viewpoint is also exported in the original mesh coordinate frame so it can be visualized together with the original `.ply` file in MeshLab.

### Build

From the repository root inside the container:

```bash
cmake -S tasks -B tasks/build
cmake --build tasks/build -j4
```

This builds both executables:

```bash
tasks/build/bin/task1
tasks/build/bin/task3
```

### Run

The executables now resolve the shared `tasks/` asset directories internally, so they can be run from any working directory after CMake configuration.

Self-test mode:

```bash
cd /workspace
./tasks/build/bin/task3
```

What self-test does:

- loads `tasks/3d_models/obj_000020.ply`
- creates a hidden target image from a known viewpoint
- runs the coarse-to-fine search
- saves the best recovered viewpoint and its rendered image

Run with a custom object and target image:

```bash
cd /workspace
./tasks/build/bin/task3 obj_000020 /absolute/path/to/target.png
```

If you prefer a repository-relative target path, run for example:

```bash
./tasks/build/bin/task3 obj_000020 tasks/task3/target_images/obj_000020/target.png
```

If you also want to save all searched viewpoints for later visualization:

```bash
./tasks/build/bin/task3 obj_000020 tasks/task3/target_images/obj_000020/target.png track_points
```

### Expected Output

During execution, the program prints the current best score as the search progresses and then reports:

- final best score
- number of searched viewpoints
- total computation time
- recovered viewpoint parameters

It always saves:

- `test_0.txt`: summary of the best pose
- `best_view_test_0.png`: rendered best view

If `track_points` is passed on the command line, it also saves:

- `searched_views_test_0.csv`: all evaluated viewpoints with order, stage, score, and both normalized/original coordinates
- `searched_views_test_0.ply`: all evaluated viewpoints as a colored point cloud
- `searched_trajectory_test_0.obj`: the same viewpoints connected in search order as a polyline

### MeshLab Visualization

The searched viewpoint exports are written in the original mesh coordinate frame, so they overlay directly on the original object file.

To visualize everything in one MeshLab window:

1. Open MeshLab.
2. Import the object mesh:
   `File > Import Mesh`
   Choose `tasks/3d_models/obj_000020.ply`
3. Append the searched camera positions:
   `File > Append Mesh`
   Choose `tasks/task3/results/obj_000020/searched_views_test_0.ply`
4. Optionally append the search trajectory line:
   `File > Append Mesh`
   Choose `tasks/task3/results/obj_000020/searched_trajectory_test_0.obj`

Useful display settings:

- Open the `Layer Dialog` to toggle the mesh, points, and trajectory on and off.
- For the searched points, enable vertex display / point rendering and increase point size if needed.
- The exported point colors indicate search stage:
  - red: Stage 0
  - orange: Stage 1
  - green: Stage 2

If the OBJ trajectory line is hard to see in your MeshLab view, the point cloud `searched_views_test_0.ply` is still the main reliable visualization of all searched viewpoints.
