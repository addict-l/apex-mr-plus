# panda-skillnet-ros2

面向 **Franka Emika Panda（7-DOF）** 单/双臂协作装配的 **ROS 2 Humble** 任务与运动规划（TAMP）、并发调度与在线故障恢复系统。

本项目将自研双臂技能规划网络（`SkillNet`）、时序规划图并发调度（`TPG`）、纯 C++ 运动学与精确碰撞引擎（`Pinocchio 4.1` + `Coal 3.0`）以及在线故障恢复闭环重构为标准的 6 包 `colcon` 工作空间，支持 Docker 容器化一键构建、`ros2_control` 假硬件闭环验证与 `franka_ros2` 真机部署接口对齐。

---

## 系统架构

```mermaid
flowchart TB
    Client["Task Client / CLI"] -->|"Action: /run_assembly_task"| Orch["task_orchestrator_node<br/>(任务与在线恢复协调)"]

    Orch -->|"Service: /plan_task & /replan_from_state"| Planner["dualarm_skillnet_planner<br/>(SkillNet 三值规划 + HMax/PDB + cut)"]
    Orch -->|"Service: /compile_tpg"| Compiler["tpg_compiler_node<br/>(7-DOF IK + Ruckig 平滑 + TPG 编译)"]
    Compiler <-->|"进程内 C++ 绑定 / 批量碰撞服务"| Geom["dualarm_geometry_cpp<br/>(C++ rclcpp LifecycleNode · Pinocchio/Coal)"]

    Orch -->|"Action: /execute_tpg<br/>(支持 Cancel 安全停与 TPG 拼接)"| Exec["tpg_executor_node + safety_guard<br/>(事件式 Type-1/Type-2 并发调度)"]

    Exec -->|"FollowJointTrajectory"| Arms["/left_arm_controller & /right_arm_controller"]
    Exec -->|"GripperCommand / Grasp Bridge"| Grip["/left_gripper & /right_gripper"]

    Arms --> Backend["底层控制器后端<br/>① ros2_control Mock 硬件<br/>② franka_ros2 真机部署接口 (人工激活)"]
    Grip --> Backend

    Backend -->|"/joint_states (SensorDataQoS)"| RSP["robot_state_publisher (URDF -> TF2)"]
    Backend -->|"/joint_states · /scene/object_poses · /robot_state"| Est["state_estimator_node (数值 -> 符号事实)"]
    Backend --> Mon["fault_monitor_node (R1/R2/R6/R7 检测)"]
    Exec -->|"节点执行事件"| Mon

    Est -->|"/world_fact_state (Reliable+TransientLocal)"| Orch
    Mon -->|"/fault_events (FaultReport)"| Orch
    Geom -->|"/planning_scene/markers"| Viz["RViz2 · rosbag2 回放审计"]
    RSP -->|"/tf · /tf_static"| Viz
```

---

## 工作空间结构（6 个 ROS 2 Package）

```text
panda-skillnet-ros2/
├── assets/
│   ├── skills/                     # 声明式技能库（blocks_v1.toml）
│   ├── panda_workcell/             # 适配 Panda 原装夹爪（80 mm）的实物尺寸目录与四类装配任务
│   └── tasks/                      # 符号规划参考任务集
├── docker/                         # Ubuntu 22.04 + ROS 2 Humble + Pinocchio/Coal + Ruckig 容器配置
├── docs/
│   └── FRANKA_REAL_BRINGUP_CHECKLIST.md  # Franka Panda 真机上机前核对清单
└── ros2_ws/src/
    ├── dualarm_interfaces/         # 8 .msg / 5 .srv / 2 .action 自定义接口定义
    ├── dualarm_description/        # 单/双 Panda + Hand + 工作台 URDF/Xacro、SRDF、TF2 与 RViz2 配置
    ├── dualarm_geometry_cpp/       # C++ rclcpp LifecycleNode：Pinocchio/Coal 7-DOF FK/IK/碰撞 + Python 进程内绑定
    ├── dualarm_skillnet_planner/   # rclpy 节点：封装 SkillNet 规划内核、cut 排除与在途重搜
    ├── dualarm_motion_tpg/         # 7-DOF 避障编译、Ruckig 平滑、FCI 校验、TPG ActionServer 与 safety_guard
    └── dualarm_recovery_bringup/   # 状态估计、故障监控、任务协调、ros2_control/真机 Launch 与 rosbag2 审计
```

---

## 核心工程特性

- **C++ 进程内高速几何碰撞 + Lifecycle 服务双通道**：`dualarm_geometry_cpp` 基于 C++ `Pinocchio 4.1` 与 `Coal 3.0` 构建，规划内层高频查询通过 `python.cpp` 进程内直连避免 DDS 序列化开销；对外同时提供 `rclcpp_lifecycle::LifecycleNode` 服务（`SolveIk7Dof`、`CheckCollisionBatch`）与 RViz2 `MarkerArray` 可视化。
- **面向 Franka Emika Panda FCI 的 7-DOF 平滑与门控**：基于 Ruckig 生成 $C^2$ 平滑轨迹并支持 `normal`（40%/30%/25%）与 `first_bringup`（15%/15%/10%）两档速度/加速度/Jerk 限幅；`safety_guard` 在每条 `FollowJointTrajectory` 下发前独立校验 7 轴维度、起点连续性、FCI 限幅、桌面电子围栏与全程碰撞，任一不通过即拦截。
- **事件驱动 TPG 并发排程与在线恢复闭环**：`tpg_executor_node` 维护 Type-1（臂内顺序）与 Type-2（跨臂同步）依赖图，支持 `ExecuteTpg` Cancel 安全停、已完成节点冻结与新 TPG 拼接；联调 `state_estimator` 与 `fault_monitor` 实现空抓滑落（R1）、暂态 Reflex（R2）、路径实体障碍（R6）与单臂限速（R7）的在线检测、带 cut 重规划与续跑。
- **面向真机的安全部署与可复现回放**：`franka_real.launch.py` 对齐 `franka_ros2` 命名空间与夹爪桥接，所有运动与夹爪桥节点默认 `unconfigured` 启动，支持 `dry_run_only=true` 零硬件目标预检，并内置双 DDS 域 `rosbag2` 录制回放字节级一致审计。

---

## 同容器优化前后实测

基线为 `cbe40eb`。两版均在同一 Compose 服务的 Ubuntu 22.04.5 / ROS 2 Humble、AMD Ryzen 7 8745H、Release 构建上运行。每版先用独立 DDS 域运行一次 M5 全部四类故障，再用一个新进程顺序导出四项 Panda 任务。表中为单次墙钟秒数，包含初始化开销；编译取服务返回的 `compile_time_ms`，不计 JSON 写盘。小数保留三位。

| 任务 | 符号规划 前 → 后 (s) | normal 编译 前 → 后 (s) | first_bringup 编译 前 → 后 (s) | 最优符号 makespan (s，两版相同) |
|---|---:|---:|---:|---:|
| 单臂取放 | 0.179 → 0.154 | 2.999 → 1.571 | 5.201 → 2.662 | 38.291 |
| 双臂空中交接回归 | 0.077 → 0.051 | 21.658 → 6.568 | 48.375 → 14.213 | 56.706 |
| 三层塔 | 2.944 → 0.126 | 39.260 → 11.277 | 73.064 → 20.556 | 108.149 |
| 悬臂装配 | 3.759 → 3.419 | 55.843 → 13.755 | 106.062 → 27.406 | 108.498 |

八份轨迹合计编译耗时从 **352.461 s 降至 98.008 s**，加速 **3.60 倍**。

`solveIkMultiSeed` 在 C++ 内筛选肩肘和 q7 冗余解；`planRoute` 使用确定性双向 RRT-Connect、逐边插值检查和 Shortcut。`checkTrajectoryBatch` 在一个调用中校验整段 100 Hz 轨迹，复用 Coal 场景。场景几何、物体归属或接触许可变化会使对应缓存失效。四项任务、两个速度档共 **126 段、25,461 点**均通过包内 FCI 验证器。逐点比较两版的时间、位置、速度、加速度，最大差值均为 0。

同时启用 HMax 与 PDB 时，规划器先在 0.3 s、2,000 次扩展上限内用 HMax A* 搜索，取得最优性证书即可结束。其余任务在剩余预算内使用 PDB 与 HMax；完整 PDB 可在同一进程内复用，要求动作、目标、工位结构和能力等语义一致，且覆盖查询初态。单独固定 `PYTHONHASHSEED=0` 的对照中，四项任务的最优性证书均为 1。悬臂冷启动在该次对照中为 3.436 → 3.671 s；另一次同进程重复规划依次为 3.578、2.927、2.811 s。缓存收益和短探测开销取决于任务与进程寿命。

| M5 故障 | 故障至重新下发 前 → 后 (s) | 恢复轨迹重编 前 → 后 (s) |
|---|---:|---:|
| R1 空抓 | 3.460 → 2.328 | 2.629 → 1.406 |
| R6 路径障碍 | 5.541 → 1.824 | 4.819 → 1.163 |
| R7 限速 | 6.378 → 3.645 | 5.689 → 3.041 |
| R2 Reflex | 3.743 → 2.194 | 3.097 → 1.565 |

最终无筛选构建 6 个包，用时 10.015 s；全量测试 420.146 s，**138 项通过，0 错误、0 失败、0 跳过**。mock 控制器启动成功后，执行器本地完成配置和激活，避免 DDS 状态转换应答丢失导致首个目标被拒绝。

### 固定桌面中转区

面向实物部署的双臂交接任务使用 `assets/panda_workcell/relay_zone.toml`。右臂将工件放在台面、放开并撤离，左臂随后重新抓取。原 `handover.toml` 保留为空中交接回归。任务通过现有 `PlanTask`、`CompileTpg` 和 `ExecuteTpg` 接口运行。工装参数与实物放行步骤见[上机前检查表](docs/FRANKA_REAL_BRINGUP_CHECKLIST.md)。

`buffer_zone` 相对台面的范围为 x ∈ [−0.14, 0.14] m、y ∈ [−0.26, 0.12] m，槽底世界高度为 0.400 m。C++ 搜索器先采样 x/y/yaw 粗网格，再在可行候选附近细化。对交付和接收臂逐段检查带载放置、撤离、预抓、夹持、提起与送达。可行候选按关节行程减去加权净距与可操作度评分，取已检候选中的最低分。所选位姿、评分和场景绑定到编译上下文。固定对照使用原工位 (0, −0.30) m，位于新搜索区域以外。

| 场景 | 台面落点 x/y (m)，yaw | 全图双臂总行程 (rad) | 轨迹耗时 normal / first_bringup (s) | 双臂最小净距 normal / first_bringup (mm) |
|---|---|---:|---:|---:|
| 原固定点 | (0, −0.30)，0° | 42.098 | 21.27 / 44.46 | 238.158 / 236.682 |
| 无障碍优化 | (−0.035, −0.070)，−22.5° | 37.134 | 17.94 / 35.62 | 278.873 / 280.176 |
| 中心有障碍 | (0.140, −0.1175)，0° | 39.161 | 19.12 / 38.94 | 198.072 / 198.946 |

行程为两臂全部七轴在整张图各采样间隔的绝对位置变化之和，耗时为带依赖调度后的轨迹时长。三种场景中包含许可接触的全场最小间隙均为 0 m。中心障碍块为 120 × 110 × 110 mm，世界中心为 (0, −0.070, 0.455) m。固定原最优位姿时编译被拒绝；重新搜索后，候选过渡采样中的双臂／工件至障碍最低净距为 40.17 mm。标准档在 `ros2_control` mock 上完成 14 个节点、14 条依赖，闭环耗时 22.845 s，实测双臂最小净距 198.072 mm。所有桌面中转对照均通过两档 FCI 校验。另从公开 RunAssemblyTask 入口运行无障碍首上机档，78.081 s 完成规划、编译和 mock 装配。

### 复测方法

桌面中转的三种场景、两个速度档另覆盖 **84 段、17,819 点**，逐段通过 `dualarm_motion_tpg.fci_validator`。mock 执行和故障恢复导出的轨迹文件也已用同一模块独立复核。

在每个待比较的版本中进入同一个 Compose 服务。每版单独保存导出并使用相同的机器、构建类型和任务顺序。恢复报告的 `recoveries[].resume_s` 是故障至重新下发耗时。`relay_normal.json` 与 `relay_first_bringup.json` 由桌面中转对照测试写入 `/workspace/out/`。

```bash
cd /workspace/ros2_ws
colcon build --symlink-install
source install/setup.bash
cd /workspace
ROS_DOMAIN_ID=87 python3 -m pytest -q ros2_ws/src/dualarm_recovery_bringup/test/test_m5_recovery.py
ros2 run dualarm_motion_tpg export_trajectories --output out/benchmark
python3 -m dualarm_motion_tpg.fci_validator out/benchmark/*.json --report out/fci.json
cd ros2_ws
colcon test --return-code-on-test-failure && colcon test-result --verbose
```

---

## 快速开始

### 1. 构建并启动 ROS 2 Humble 开发容器
```bash
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm ros2_dev
```
> 如国内网络拉取 apt 较慢，可追加镜像源参数：`--build-arg UBUNTU_MIRROR=https://mirrors.ustc.edu.cn/ubuntu --build-arg ROS2_MIRROR=https://mirrors.ustc.edu.cn/ros2/ubuntu`

### 2. 编译工作空间并运行全量测试
```bash
cd /workspace/ros2_ws
colcon build --symlink-install
source install/setup.bash

# 运行全部 6 个包的单元测试与 launch 集成测试
colcon test --return-code-on-test-failure
colcon test-result --verbose
```

### 3. 启动单/双臂假硬件完整装配与恢复栈
```bash
# 双臂模式（默认开启 first_bringup 低速档）
ros2 launch dualarm_recovery_bringup assembly.launch.py arm_mode:=dual first_bringup:=true

# 在同一容器的另一终端，将桌面中转任务交给上述 mock 栈
ros2 action send_goal /run_assembly_task dualarm_interfaces/action/RunAssemblyTask \
  "{task_toml_path: /workspace/assets/panda_workcell/relay_zone.toml, arm_mode: dual, first_bringup: true, enable_recovery: true}"

# 单臂模式
ros2 launch dualarm_recovery_bringup assembly.launch.py arm_mode:=single first_bringup:=true
```

### 4. 查看模型、执行 `rosbag2` 回放审计或生成真机部署配置
```bash
# 单/双 Panda URDF 与 TF2 描述启动
ros2 launch dualarm_description description.launch.py arm_mode:=dual

# 隔离 DDS 域录制、回放与 FCI 审计
ros2 run dualarm_recovery_bringup panda_bag_audit --output /workspace/out/rosbag_audit.json --record-domain 76 --replay-domain 77

# 生成 Franka Panda 现场部署配置模板（示例 IP，上机前替换为现场控制柜地址）
ros2 run dualarm_recovery_bringup generate_franka_deployment \
  --arm-mode dual --left-robot-ip 192.0.2.10 --right-robot-ip 192.0.2.11 \
  --output-dir /workspace/out/fer_deployment
```

---

## 真机安全说明

当前仓库的自动化测试与回放均在 **Ubuntu 22.04 / ROS 2 Humble 容器内的 `ros2_control` mock 后端与离线干跑模式**下完成，**未在无人值守条件下驱动真实机械臂**。

上 **Franka Emika Panda（FER）** 真机试验前，务必逐项完成 [docs/FRANKA_REAL_BRINGUP_CHECKLIST.md](docs/FRANKA_REAL_BRINGUP_CHECKLIST.md)，重点核对：
1. 控制箱 Desk 系统版本与现场 `libfranka` / `franka_ros2` 驱动分支兼容；
2. 45 mm 工件对 30 N 夹持力的实际耐受性与防滑表现，以及实测夹爪接触确认；
3. 保持 `first_bringup:=true`（15% 速度 / 10% Jerk）与人员手持 User Stop，人工完成 Lifecycle `configure -> activate`，先单臂空跑再抓件、再切双臂。
