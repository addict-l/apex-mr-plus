# Temporal plan graphs and execution timelines

[Simulation archive](../../) · [Original file checksums](SHA256SUMS)

## Phase 4 · Final Release v2

[![Dual-arm TPG timelines for free reach and four handovers, comparing v1.3.5 and Phase 4 v2](phase4_v2/fig3_v2_dual_arm_timelines.png)](phase4_v2/fig3_v2_dual_arm_timelines.png)

The left column shows free reach and the right column shows restricted reach. Each row compares the two arms on a common clock. The dark bars represent skills and the light bars represent poses.

| Scheduled assembly time | Planning time and speedup |
| :---: | :---: |
| [![Makespan comparison](phase4_v2/fig1_makespan_comparison_v2.png)](phase4_v2/fig1_makespan_comparison_v2.png) | [![Planning time and speedup](phase4_v2/fig2_planning_wallclock_and_speedup.png)](phase4_v2/fig2_planning_wallclock_and_speedup.png) |

## Nine-block bridge · v1.3.5

### Mode A · Free reach

[![Mode A temporal plan graph](paper_figures/fig_apex_mr_mode_a.png)](paper_figures/fig_apex_mr_mode_a.pdf)

### Mode B · Four handovers

[![Mode B temporal plan graph](paper_figures/fig_apex_mr_mode_b.png)](paper_figures/fig_apex_mr_mode_b.pdf)

### Recovery · Switching from Mode A to Mode B

[![Recovery temporal plan graph](paper_figures/fig_apex_mr_recovery.png)](paper_figures/fig_apex_mr_recovery.pdf)

[Mode A PDF](paper_figures/fig_apex_mr_mode_a.pdf) · [Mode B PDF](paper_figures/fig_apex_mr_mode_b.pdf) · [Recovery PDF](paper_figures/fig_apex_mr_recovery.pdf)

## Early scenes

Each preview links to its original SVG.

| Scene | Execution timeline | Dependency graph |
| :--- | :---: | :---: |
| 1 | [![Scene 1 timeline](scene1/normal_execution_timeline.png)](scene1/normal_execution_timeline.svg) | [![Scene 1 graph](scene1/normal_pipeline_tpg.png)](scene1/normal_pipeline_tpg.svg) |
| 3 | [![Scene 3 timeline](scene3/scene3_execution_timeline.png)](scene3/scene3_execution_timeline.svg) | [![Scene 3 graph](scene3/scene3_tpg.png)](scene3/scene3_tpg.svg) |
