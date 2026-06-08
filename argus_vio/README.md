# Argus VIO

A lightweight, **tightly-coupled monocular MSCKF** (Multi-State Constraint Kalman Filter) Visual–Inertial Odometry node for **ROS 2 Humble on Ubuntu 22.04**.

- Subscribes to `/cam/image_raw` (`sensor_msgs/Image`, monocular) and `/imu` (`sensor_msgs/Imu`)
- Publishes `/vio/odometry` (`nav_msgs/Odometry`, full 6×6 covariance, frames: `global → imu`)
- Depends only on **Eigen3 + OpenCV4 + yaml-cpp**, ~1.7 k LoC of C++17 — no Ceres / GTSAM / g2o
- Supports both fisheye (equidistant / KB4) and radial-tangential distortion models
- Consumes Kalibr's `T_cam_imu` extrinsic and `timeshift_cam_imu` time offset directly

---

## 1. Architecture

```
IMU samples ─► IMU midpoint integration + 15×15 error-state covariance propagation
                  │
Image ───────► KLT optical flow (Shi-Tomasi corners + pyramidal LK + RANSAC)
                  │
                  ▼
        Augment new camera clone (sliding window, default 15)
                  │
                  ▼
     On feature loss / window full: linear DLT triangulation + chirality check
                  │
                  ▼
     Stack 2K-row Jacobian, project H_f away via left null space (QR)
                  │
                  ▼
       χ² gating → Joseph-form EKF update → marginalize oldest clone
```

Error-state vector (size `15 + 6·N_clones`):

```
[ δθ_imu | δp_imu | δv_imu | δb_g | δb_a | δθ_c1 | δp_c1 | … | δθ_cN | δp_cN ]
    3        3        3       3      3       3       3            3       3
```

---

## 2. Installation

```bash
# 1) ROS 2 Humble + build tools
sudo apt update
sudo apt install -y \
  ros-humble-desktop ros-humble-cv-bridge ros-humble-image-transport \
  python3-colcon-common-extensions \
  libeigen3-dev libopencv-dev libyaml-cpp-dev \
  build-essential cmake git

# 2) colcon workspace
mkdir -p ~/argus_ws/src
cp -r /path/to/argus_vio ~/argus_ws/src/

# 3) Build
cd ~/argus_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select argus_vio
source install/setup.bash
```

`--symlink-install` lets you edit YAML / launch / Python files without rebuilding — just restart the node. C++ changes still require a rebuild.

---

## 3. Calibration

Copy `config/calibration.yaml` and edit it for your sensor:

```yaml
camera:
  width: 640
  height: 480
  fx: 546.84
  fy: 546.64
  cx: 320.13
  cy: 233.44
  distortion_model: equidistant       # radtan | equidistant | fisheye | kb4
  distortion: [0.36, 0.30, -0.69, 0.72, 0.0]   # fisheye uses first 4; radtan uses 5

imu:
  # Continuous-time noise/bias-walk densities (per √Hz)
  gyro_noise: 1.7e-4
  accel_noise: 2.0e-3
  gyro_bias_walk: 1.9e-5
  accel_bias_walk: 3.0e-3

extrinsic:
  # Camera pose expressed in the IMU/body frame.
  # Hamilton quaternion (w, x, y, z) and translation (meters).
  # If you have Kalibr's T_cam_imu, invert it: T_imu_cam = inv(T_cam_imu).
  q_ic: [0.005, 0.0005, 0.9999, -0.0126]
  p_ic: [0.0306, -0.0033, -0.0110]

# Kalibr convention: t_imu = t_cam + timeshift_cam_imu
timeshift_cam_imu: -0.0377

filter:
  max_clones: 15
  pixel_noise_norm: 0.0018             # σ on the normalized image plane
  min_obs_for_update: 4

gravity: [0.0, 0.0, -9.81]
```

**Converting Kalibr extrinsics**: Kalibr's `T_cam_imu` is the IMU→camera transform; Argus wants the camera pose expressed in the IMU frame (`q_ic`, `p_ic`). Invert it once and paste the result into the YAML:

```python
import numpy as np
T_cam_imu = np.array([...])                # from Kalibr
T_imu_cam = np.linalg.inv(T_cam_imu)
R_ic, p_ic = T_imu_cam[:3, :3], T_imu_cam[:3, 3]
# convert R_ic to Hamilton quaternion (w, x, y, z) -> q_ic
```

---

## 4. Running

```bash
ros2 launch argus_vio argus_vio.launch.py \
  image_topic:=/cam0/image_raw \
  imu_topic:=/imu0 \
  config_path:=$(ros2 pkg prefix argus_vio)/share/argus_vio/config/calibration.yaml
```

Overridable launch arguments / parameters:

| Parameter | Default |
|---|---|
| `image_topic` | `/cam/image_raw` |
| `imu_topic` | `/imu` |
| `odom_topic` | `/vio/odometry` |
| `global_frame` | `global` |
| `body_frame` | `imu` |
| `config_path` | `share/argus_vio/config/calibration.yaml` |

**Startup order matters**: start the VIO node first → start the sensor driver or play the rosbag → keep the rig **stationary for ~0.5 s** so the filter can estimate initial gravity direction and gyro bias → then start moving.

---

## 5. Output format

```
header.stamp        Image timestamp (with timeshift_cam_imu compensation applied)
header.frame_id     "global"
child_frame_id      "imu"
pose.pose           IMU pose in world frame
pose.covariance     6×6 [x, y, z, roll, pitch, yaw]   (m² / rad²)
twist.twist.linear    body-frame linear velocity (m/s)
twist.twist.angular   body-frame angular velocity = latest gyro − bg (rad/s)
twist.covariance    6×6 [vx, vy, vz, wx, wy, wz]
```

Units follow ROS REP-103: meters, radians, seconds, m/s², etc. (strict SI).

The **angular-velocity variance** block uses `σ_g² · 200 Hz + Cov(b_g)` as a representative per-sample variance. If your IMU does not run at 200 Hz, edit `kAssumedImuRateHz` in `src/argus_vio_node.cpp` and rebuild.

---

## 6. Tuning

**A. YAML-only knobs (no rebuild needed)**

| Parameter | Effect when increased |
|---|---|
| `filter.pixel_noise_norm` | Smoother output, less visual trust — cures "position jitter" |
| `filter.min_obs_for_update` | More robust, but fewer features qualify — cures "outlier contamination" |
| `filter.max_clones` | Longer baseline → better triangulation, less drift; CPU grows O(N²) |
| `imu.accel_noise` | Position/velocity prediction uncertainty grows faster → more reliance on visual updates |
| `imu.gyro_noise` | Orientation relies more on visual updates |

**B. Rebuild required — `include/argus_vio/feature_tracker.hpp::TrackerConfig`**

| Field | Default | Purpose |
|---|---|---|
| `max_features` | 150 | Max tracked features per frame |
| `min_distance` | 20 | Min pixel distance between new corners |
| `quality_level` | 0.01 | Shi-Tomasi quality threshold |
| `klt_window` | 21 | KLT optical-flow window |
| `klt_pyramid_levels` | 3 | Pyramid levels (handles large motion) |

**C. Rebuild required — `include/argus_vio/msckf.hpp::MsckfConfig`**

| Field | Default | Purpose |
|---|---|---|
| `chi2_thresh_factor` | 2.5 | χ² gating multiplier |
| `enable_qr_compression` | true | Disable for unscaled Jacobians (slower but more direct) |

**Symptom → first parameter to try**

| Symptom | Tune this |
|---|---|
| Position slowly drifts; vision doesn't seem to take over | `pixel_noise_norm` to 0.005–0.01; `max_features` ≥ 200 |
| Output jittery | Decrease `pixel_noise_norm`; decrease `accel_noise` |
| Slow startup convergence | Enlarge the initial covariances in the `Msckf` constructor |
| Loses tracking in low-texture scenes | `quality_level` 0.01 → 0.005, raise `max_features` |
| Loses tracking on fast / blurred motion | `klt_window` 21 → 31, `klt_pyramid_levels` 3 → 4 |
| CPU usage too high | `max_clones` 15 → 10, `max_features` 150 → 80 |

**Tuning rule of thumb**: change one parameter at a time and replay the same rosbag so you can attribute the effect.

---

## 7. Troubleshooting

**No `/vio/odometry` output at all**

- `ros2 topic hz /imu` — confirm IMU is publishing at ≥ 50 Hz
- `ros2 topic hz /cam/image_raw` — confirm camera frames arrive
- Look for `Loaded calibration from ...` in the node log; if absent, the YAML path is wrong
- Make sure the rig was stationary for ≥ 0.5 s at startup (dynamic init breaks gravity alignment)

**Pose covariance has negative diagonals**

EKF has numerically diverged. Common causes: long-running roundoff accumulation, `pixel_noise_norm` set too small, severely mis-tuned IMU noise.
Restart the node; raise `pixel_noise_norm` to 0.005; re-estimate IMU noise with [allan_variance_ros](https://github.com/ori-drs/allan_variance_ros).

**Position drifts linearly at a few cm/s**

Initial gravity alignment is typically off by ~0.5° (rig wasn't perfectly still at startup), and the residual acceleration `g·sin(θ)` is being integrated. Restart with the rig completely still.

**Position doesn't respond to motion**

Visual updates aren't firing. Add a temporary log in `src/msckf.cpp::addImage` printing `tracked.size()` and the accumulated `total_rows` to confirm the KLT tracker and EKF update path are actually executing.

**Units look off by ~10×**

Run `ros2 topic echo /imu` and check `linear_acceleration.z` while stationary — it should be ≈ ±9.81, not ±1.0. If it's ±1.0, your IMU driver reports in g; multiply by 9.81 in the driver before publishing.

---

## 8. Limitations

- **Monocular only** — scale comes entirely from the IMU; pure-rotation scenes are unobservable for scale
- **No loop closure** — pure odometry, drift accumulates over long runs
- **No online extrinsic / time-offset estimation** — both must be calibrated offline (Kalibr recommended)
- **No First-Estimates Jacobians (FEJ)** — long-term consistency degrades after ~10 minutes
- **Initialization requires standstill** — moving-start is not supported
- Best suited for moderate-dynamics use cases (handheld, AGVs, low-speed UAVs). For high-dynamics automotive workloads, use OpenVINS / VINS-Fusion instead.

---

## 9. File layout

```
argus_vio/
├── CMakeLists.txt
├── package.xml
├── README.md
├── config/
│   └── calibration.yaml
├── launch/
│   └── argus_vio.launch.py
├── include/argus_vio/
│   ├── types.hpp
│   ├── math_utils.hpp
│   ├── imu_processor.hpp
│   ├── feature_tracker.hpp
│   └── msckf.hpp
└── src/
    ├── argus_vio_node.cpp
    ├── math_utils.cpp
    ├── imu_processor.cpp
    ├── feature_tracker.cpp
    └── msckf.cpp
```

---

## License

MIT.
