# Dual-arm assembly in CoppeliaSim

**1.x · Read-only research archive** &nbsp; / &nbsp; [Active Panda workspace](../panda_ros2/) &nbsp; / &nbsp; [Project overview](../README.md)

Two simulated six-axis arms build two piers from eight blocks, then seat the deck across them. Giving either arm access to both stock areas takes 35.36 s. Restricting their reach forces four gripper-to-gripper exchanges and extends the schedule to 58.01 s.

[![Bridge assembly in CoppeliaSim](docs/media/bridge.gif)](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4)

| Run | Recording | Scheduled duration | Replay samples |
| :--- | :--- | ---: | ---: |
| [B1](evidence/v2/B1/) · Free reach | [Overview](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-a.mp4) | 35.361 s | 5,144 |
| [B2](evidence/v2/B2/) · Restricted reach | [Overview](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/mode-b.mp4) · [Close-up](https://raw.githubusercontent.com/addict-l/apex-mr-plus/main/sim_coppeliasim/docs/media/handovers.mp4) | 58.006 s | 7,205 |
| [B3](evidence/v2/B3/) · Staggered stock | [Validation record](evidence/v2/B3/validation.json) | 41.049 s | 4,419 |

The simulator recorded nine seated pieces, four support zones, both arms home and zero unauthorized collisions at the sampled poses in every replay. [The original B1 aggregate flag](evidence/README.md#why-the-b1-judge-aggregate-reads-false) also includes a failed graph query. The archive preserves that flag and the corresponding edge check.

## Dual-arm timelines

[![Dual-arm TPG timelines for free reach and four handovers, comparing v1.3.5 and Phase 4 v2](docs/figures/phase4_v2/fig3_v2_dual_arm_timelines.png)](docs/figures/phase4_v2/fig3_v2_dual_arm_timelines.png)

The upper panels show the frozen v1.3.5 schedules. The lower panels show the selected Phase 4 runs. In Mode A, splitting the motions around the shared corridor allows 0.510 s of overlap. In both modes, a direct return home saves another 1.848 s.

[Original figures](docs/figures/) · [Mode A](docs/figures/paper_figures/fig_apex_mr_mode_a.pdf) · [Mode B](docs/figures/paper_figures/fig_apex_mr_mode_b.pdf) · [Recovery](docs/figures/paper_figures/fig_apex_mr_recovery.pdf)

## Inspect the archive

Run the following commands from `sim_coppeliasim/` with Python 3.11. Both checks use the standard library.

```bash
python bridge/compile.py inputs
python evidence/verify.py
```

- [SkillNet](dualarm_skillnet/) contains the v1.3.5 task planner, simulator adapters and recovery code.
- [Bridge compiler](bridge/) includes the selected motion-planning code and input plans. Recompilation needs the original geometry assets.
- [Replay evidence](evidence/) includes the three graphs, synchronized samples, validation reports and SHA-256 receipts.

The bridge results use the simulation study's **Final Release v2** from November 26, 2026. This release name belongs to the 1.x study. The ROS 2 port has its own version history.

## Earlier experiments

The [frozen research bundle](https://github.com/addict-l/apex-mr-plus/tree/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt) keeps the original [presentation](https://github.com/addict-l/apex-mr-plus/blob/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt/ppt_and_media/DualArm_SkillNet_APEX_MR_Presentation.pdf), [four generalization demos](https://github.com/addict-l/apex-mr-plus/tree/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt/ppt_and_media/videos) and [116 recovery cases](https://github.com/addict-l/apex-mr-plus/blob/eaf0132e0886c51955a4ebe903b9bbe136f7ff2f/frozen_v135_algorithm_and_ppt/algorithm/recovery_demo_evidence/benchmark/recovery_benchmark_report.md). Those experiments predate the schedules above. Initial scene imports and intermediate branches remain available under [archive tags](https://github.com/addict-l/apex-mr-plus/tags).
