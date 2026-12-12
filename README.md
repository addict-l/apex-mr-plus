<h1 align="center">APEX-MR+</h1>

<p align="center">
  <strong>Dual-arm assembly planning, scheduling and fault recovery</strong><br>
  <a href="#franka-panda-on-ros-2">ROS 2 Humble</a> &nbsp; / &nbsp;
  <a href="#coppeliasim">CoppeliaSim</a> &nbsp; / &nbsp;
  <a href="#temporal-plan-graphs">TPG figures</a> &nbsp; / &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; / &nbsp;
  <a href="panda_ros2/README.md">中文文档</a>
</p>

APEX-MR+ plans how two arms build a structure together, when they can move in parallel and how to resume after a failed grasp. The [Panda workspace](panda_ros2/) is the active ROS 2 project. The [CoppeliaSim archive](sim_coppeliasim/) preserves the original bridge experiments.

[![Two simulated arms transfer blocks and finish a bridge in CoppeliaSim](sim_coppeliasim/docs/media/bridge.gif)](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4)

<p align="center">
  <strong>1.x archive · CoppeliaSim · Dual UR5 scene</strong><br>
  <a href="https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/handovers.mp4">Handover close-up · 15 s</a> &nbsp; / &nbsp;
  <a href="https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4">Full assembly · 58 s</a> &nbsp; / &nbsp;
  <a href="https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-a.mp4">Free reach · 35 s</a>
</p>

## Franka Panda on ROS 2

**2.0 · Active development · Six ROS 2 Humble packages · 138 tests passed**

[SkillNet](panda_ros2/ros2_ws/src/dualarm_skillnet_planner/) assigns tasks to two 7-axis arms. The [C++ motion planner](panda_ros2/ros2_ws/src/dualarm_geometry_cpp/) uses Pinocchio and Coal to check reachability and collisions. The [executor](panda_ros2/ros2_ws/src/dualarm_motion_tpg/) follows a temporal plan graph (TPG), so each arm can start its next motion as soon as its dependencies clear.

**Tabletop relay.** The right arm places a block on the table and withdraws before the left arm picks it up. When an obstacle covers the preferred spot, the [relay planner](panda_ros2/ros2_ws/src/dualarm_geometry_cpp/src/relay.cpp) selects another pose. In the mock run, the arms completed the transfer with **198 mm** minimum separation.

**Fault recovery.** If a grasp fails or a path becomes blocked, the [orchestrator](panda_ros2/ros2_ws/src/dualarm_recovery_bringup/dualarm_recovery_bringup/orchestrator.py) keeps completed steps, replans from the observed state and sends a new trajectory.

| Panda benchmark | Baseline | Optimized |
| :--- | ---: | ---: |
| [Tower](panda_ros2/assets/panda_workcell/tower.toml) · symbolic planning | 2.944 s | **0.126 s** |
| [Four tasks, two speeds](panda_ros2/ros2_ws/src/dualarm_geometry_cpp/src/geometry_planning.cpp) · total compilation | 352.46 s | **98.01 s** |
| [Tabletop relay](panda_ros2/assets/panda_workcell/relay_zone.toml) · fixed vs optimized placement | 21.27 s | **17.94 s** |
| [Path obstruction](panda_ros2/ros2_ws/src/dualarm_recovery_bringup/) · fault to new command | 5.541 s | **1.824 s** |

Compilation ran **3.60× faster** across eight exports. All **25,461 samples** passed the software FCI limit checks. The [test setup](panda_ros2/README.md) uses Docker and `ros2_control` mock hardware.

## CoppeliaSim

**1.x · Nine-block bridge · Two simulated UR5 arms**

The arms stack eight blocks into two piers, then seat the deck. In Mode A either arm can reach the stock. Mode B restricts each arm’s reach, forcing four midair handovers. Watch the [15-second close-up](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/handovers.mp4) to see the grippers exchange the blocks.

| Bridge task | Frozen v1.3.5 | Phase 4 v2 | Replay samples |
| :--- | ---: | ---: | ---: |
| [Mode A · Free reach](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-a.mp4) | 38.41 s | **35.36 s** | 5,144 |
| [Mode B · Four handovers](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4) | 62.25 s | **58.01 s** | 7,205 |

Both replays finished with nine seated pieces and both arms home. The simulator recorded zero unauthorized collisions at the sampled poses. [Replay records and B1 graph check](sim_coppeliasim/evidence/) · [Motion compiler](sim_coppeliasim/bridge/)

### Phase 4 results

Read the left column for free reach and the right for handovers. The lower panels show the final schedules. Red dashed lines mark the four transfers.

[![Dual-arm schedules before and after the Phase 4 motion changes](sim_coppeliasim/docs/figures/phase4_v2/fig3_v2_dual_arm_timelines.png)](sim_coppeliasim/docs/figures/phase4_v2/fig3_v2_dual_arm_timelines.png)

| Assembly duration | Planning time and speedup |
| :---: | :---: |
| [![Bridge completion times compared across planner versions](sim_coppeliasim/docs/figures/phase4_v2/fig1_makespan_comparison_v2.png)](sim_coppeliasim/docs/figures/phase4_v2/fig1_makespan_comparison_v2.png) | [![Planning wall time and speedup by stage](sim_coppeliasim/docs/figures/phase4_v2/fig2_planning_wallclock_and_speedup.png)](sim_coppeliasim/docs/figures/phase4_v2/fig2_planning_wallclock_and_speedup.png) |

## Temporal plan graphs

These three figures follow the original v1.3.5 bridge runs. Select a graph to open its full-resolution PDF.

**Mode A · Free reach**

The arms share access to the stock and build the piers without passing blocks between grippers.

[![Mode A temporal plan graph for the free-reach bridge](sim_coppeliasim/docs/figures/paper_figures/fig_apex_mr_mode_a.png)](sim_coppeliasim/docs/figures/paper_figures/fig_apex_mr_mode_a.pdf)

**Mode B · Four handovers**

Each exchange adds cross-arm dependencies. The receiving arm grips the block before the giving arm releases it.

[![Mode B temporal plan graph showing four cross-arm handovers](sim_coppeliasim/docs/figures/paper_figures/fig_apex_mr_mode_b.png)](sim_coppeliasim/docs/figures/paper_figures/fig_apex_mr_mode_b.pdf)

**Recovery · Switching from Mode A to Mode B**

A fault interrupted assembly at 14.81 s. The planner reused **105 of 106 graph states** and finished the bridge with four handovers.

[![Recovery graph showing the executed prefix and the new four-handover schedule](sim_coppeliasim/docs/figures/paper_figures/fig_apex_mr_recovery.png)](sim_coppeliasim/docs/figures/paper_figures/fig_apex_mr_recovery.pdf)

### Early simulation scenes

The left column shows when each arm moved. The right shows what it had to wait for. In Scene 3, teal marks cross-arm task dependencies and purple marks motion conflicts. Select a preview for the original SVG.

| Scene | Execution timeline | Dependency graph |
| :---: | :---: | :---: |
| 1 | [![Scene 1 execution timeline](sim_coppeliasim/docs/figures/scene1/normal_execution_timeline.png)](sim_coppeliasim/docs/figures/scene1/normal_execution_timeline.svg) | [![Scene 1 pipeline TPG](sim_coppeliasim/docs/figures/scene1/normal_pipeline_tpg.png)](sim_coppeliasim/docs/figures/scene1/normal_pipeline_tpg.svg) |
| 3 | [![Scene 3 execution timeline](sim_coppeliasim/docs/figures/scene3/scene3_execution_timeline.png)](sim_coppeliasim/docs/figures/scene3/scene3_execution_timeline.svg) | [![Scene 3 TPG](sim_coppeliasim/docs/figures/scene3/scene3_tpg.png)](sim_coppeliasim/docs/figures/scene3/scene3_tpg.svg) |

[Original figures](sim_coppeliasim/docs/figures/) · [Graph data](sim_coppeliasim/evidence/v2/B2/) · [Research slides](https://github.com/addict-l/apex-mr-plus/blob/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt/ppt_and_media/DualArm_SkillNet_APEX_MR_Presentation.pdf)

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
