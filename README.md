<h1 align="center">APEX-MR+</h1>

<p align="center">
  <strong>Dual-arm assembly planning, scheduling and fault recovery</strong><br>
  <a href="panda_ros2/">Panda · ROS 2</a> &nbsp; / &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; / &nbsp;
  <a href="sim_coppeliasim/">Simulation archive</a> &nbsp; / &nbsp;
  <a href="panda_ros2/README.md">中文文档</a>
</p>

**2.0 · [Franka Panda](panda_ros2/)** is the active workspace. SkillNet assigns each step to an arm. A C++ planner finds collision-free joint paths, then a temporal plan graph (TPG) lets the arms move in parallel. If a grasp fails, the planner keeps completed steps and replans from the observed state.

[![Two simulated arms transfer blocks and finish a bridge in CoppeliaSim](sim_coppeliasim/docs/media/bridge.gif)](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4)

<p align="center">
  <strong>1.x archive · CoppeliaSim · Dual UR5 scene</strong><br>
  <a href="https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/handovers.mp4">Handover close-up · 15 s</a> &nbsp; / &nbsp;
  <a href="https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4">Full assembly · 58 s</a> &nbsp; / &nbsp;
  <a href="https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-a.mp4">Free reach · 35 s</a>
</p>

## Panda results

The [ROS 2 Humble benchmark](panda_ros2/README.md) covers four tasks at two speed settings. Moving inverse kinematics, path search and trajectory checks into C++ made compilation **3.60× faster**.

| Experiment | Before | After |
| :--- | ---: | ---: |
| [Trajectory compilation](panda_ros2/ros2_ws/src/dualarm_geometry_cpp/src/geometry_planning.cpp) · eight exports | 352.46 s | **98.01 s** |
| [Tower planning](panda_ros2/assets/panda_workcell/tower.toml) · symbolic search | 2.944 s | **0.126 s** |
| [Tabletop relay](panda_ros2/assets/panda_workcell/relay_zone.toml) · fixed vs optimized placement | 21.27 s | **17.94 s** |

All 25,461 samples in the eight exports passed the software FCI checks. For the Panda relay, one arm sets the block down and withdraws before the other picks it up. These results cover simulation and mock hardware.

## Dual-arm scheduling

In the [nine-block bridge simulation](sim_coppeliasim/), the final schedule cuts free-reach assembly from **38.41 to 35.36 s**. With four required handovers, it drops from **62.25 to 58.01 s**. The dashed lines mark each exchange.

[![Dual-arm TPG timelines for free reach and four handovers, comparing v1.3.5 and Phase 4 v2](sim_coppeliasim/docs/figures/phase4_v2/fig3_v2_dual_arm_timelines.png)](sim_coppeliasim/docs/figures/phase4_v2/fig3_v2_dual_arm_timelines.png)

[All TPG figures](sim_coppeliasim/docs/figures/) · [Replay checks](sim_coppeliasim/evidence/) · [Graph data](sim_coppeliasim/evidence/v2/B2/) · [Motion compiler](sim_coppeliasim/bridge/) · [Research slides](https://github.com/addict-l/apex-mr-plus/blob/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt/ppt_and_media/DualArm_SkillNet_APEX_MR_Presentation.pdf)

## Quick start

Build and test all six Panda packages in Docker. A shallow clone keeps historical assets out of the download.

```bash
git clone --depth 1 https://github.com/addict-l/apex-mr-plus.git
cd apex-mr-plus/panda_ros2
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm ros2_dev bash -ec '
  cd /workspace/ros2_ws
  colcon build --symlink-install
  source install/setup.bash
  colcon test --return-code-on-test-failure
  colcon test-result --verbose'
```

To inspect the archived simulation with just Python 3.11, run `python sim_coppeliasim/evidence/verify.py` from the repository root.

<sub>2.0 source snapshot &nbsp;·&nbsp; <code>2768bffc73edad27b322e065dd6fa3545b97e551</code> &nbsp;·&nbsp; <a href="https://github.com/addict-l/apex-mr-plus/tags">Archived branches</a></sub>
