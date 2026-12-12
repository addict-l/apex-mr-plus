# Franka Emika Panda 上机前检查表

适用于第一代 Panda（FER）、原装 Franka Hand 和本仓库的 Panda 工装。操作员与集成负责人在下表记录实测值、版本及签名。仓库的 `franka_real` 入口用于验证接口和预览指令；现场的驱动启动、控制权交接和实物试验由在场负责人另行组织。

| 现场记录 | 左臂 | 右臂（双臂模式） |
|---|---|---|
| 机械臂、夹爪序列号及系统版本 | | |
| 控制柜地址、命名空间、控制器管理器 | | |
| FER 驱动包、提交、libfranka 版本 | | |
| 安装位姿、TCP、夹爪校准记录 | | |
| 操作员、监护人、日期、放行记录 | | |

## 1. 核对型号、控制主机及驱动

- [ ] 根据铭牌和 Desk 记录每台设备的系统版本。查厂商兼容表的 **FER** 行。表中系统版本 ≥4.2.1 对应 libfranka ≥0.9.1 且 <0.10.0，机器人／夹爪服务器版本为 5／3。本项目核对的 Humble 上游提交依赖 libfranka 0.20.4。现场需要与实际系统版本匹配、经现场验证的 FER 驱动及其控制器配置。[FCI 兼容表](https://frankarobotics.github.io/docs/compatibility.html) · [核对的 Humble 依赖](https://github.com/frankarobotics/franka_ros2/blob/3b50164eabbe2d461baca007bbbbe03c024387bd/dependency.repos)
- [ ] 现场控制主机、实时内核、专用网络及单点控制权按照该型号随附手册和 FCI 要求验收。为每台设备单独记录 IP、控制器和模型前缀。Docker Desktop 的 mock 测试记录归入离线软件验收。[FCI 文档和最低要求](https://frankarobotics.github.io/docs/)
- [ ] 在模型与现场控制器间逐项核对七个有序关节的名称、弧度单位、正方向和零位。工程使用 `left_panda_joint1..7` 和 `right_panda_joint1..7`；核对现场的 FER 名称映射和实测关节值。命名空间只影响 ROS 名称，轨迹消息中的关节数组也要匹配。[上游启动参数及命名空间](https://github.com/frankarobotics/franka_ros2/blob/3b50164eabbe2d461baca007bbbbe03c024387bd/franka_bringup/launch/franka.launch.py)

## 2. 核对工装及接触条件

- [ ] 按 `assets/panda_workcell/panda_blocks_catalog.toml` 实测批次工件，记录尺寸、质量、材料和指垫状态。标准块为 60 × 45 × 40 mm，梁为 220 × 45 × 30 mm，两块临时支撑各为 60 × 45 × 20 mm。梁和标准块均跨 45 mm 短边夹持。
- [ ] 固定工作台和底座，标定 `world → worktable` 与各臂 TCP。模型台面在世界坐标 z=0.400 m，TCP 下界为 0.420 m。实测库存中心间隔至少 140 mm，并在 72 mm 预开时检查长梁两端与相邻工件的余量。
- [ ] 以台面为基准逐层测量槽底。塔为 0、40、80 mm；悬臂梁为 40 mm、配重为 70 mm。确认每个指定支承面贴合，无悬空、穿插或滑移。悬臂在配重就座、合成重心落入立柱承托范围后才能卸载临时支撑。
- [ ] 核对 Hand 最大开口 80 mm。动作中的 45 mm 指两指间净开口；`Move.width` 和 `Grasp.width` 均以米表示全宽。模型的单指几何位移包含 STL 指垫补偿，用 45 mm 标准量块校准实物，记录左右指读数和原厂开度回读。
- [ ] 厂商手册列出的可调连续抓力范围为 30–70 N。工装目录中的 30 N 是本工程的离线抓持设定。现场由集成人员验证工件耐压、表面摩擦、有效载荷和失抓后果，记录该批工件的可用抓持范围；不能确认适用性时保持离线。[Franka Hand 产品手册，第 12 页](https://download.franka.de/documents/220010_Product%20Manual%20Franka%20Hand_1.0_EN.pdf#page=12)

## 3. 在隔离容器中验收

从仓库根目录进入 Compose 服务。以下命令均在容器内运行。

```bash
cd /workspace/ros2_ws
colcon build --symlink-install
source install/setup.bash
cd /workspace
ros2 launch dualarm_recovery_bringup franka_real.launch.py --show-args
ros2 run dualarm_recovery_bringup generate_franka_deployment \
  --arm-mode dual --left-robot-ip 192.0.2.10 --right-robot-ip 192.0.2.11 \
  --output-dir /workspace/out/fer_deployment
```

- [ ] 上述 IP 属于文档示例网段。核对 `deployment.yaml` 的设备地址与接口、`controllers.yaml` 的关节顺序，以及 `feedback.yaml` 的关节反馈源。单臂配置只应出现左臂。`site_driver.launch.xml` 用于在场人员选择并核对驱动适配器，默认不包含驱动。生成现场文件前，用现场记录替换示例地址。
- [ ] 运行 `franka_real.launch.py` 的离线测试，检查 `/geometry`、`/tpg_executor` 和每侧夹爪桥默认均为 `unconfigured`。在隔离域中人工配置、激活 `/tpg_executor`。要查看每侧桥的 `~/preview`，还须逐一人工配置、激活该侧的 `/<side>_panda/gripper_bridge`。用 `dry_run_only=true` 校验新鲜测量，并核对正常档参数、陈旧状态和起点不连续的拒绝记录。
- [ ] 核对每侧 `/<side>_panda/franka_robot_state_broadcaster/robot_state` 的时间戳、模式、外力和外关节力矩。核对七轴 `/<side>_panda/franka/joint_states` 与两指 `/<side>_panda/franka_gripper/joint_states` 的采样单调且新鲜。两侧夹爪预览的动作名须分别对应各自命名空间下的 `franka_gripper/move` 和 `franka_gripper/grasp`，只有硬件实测才可用于现场抓持确认。
- [ ] 在现场适配器中验证夹爪读取失败会停止发布可用测量；断开只读数据源，确认聚合反馈过期。上游夹爪节点可能给缓存宽度加上新的发布时间，`JointState.effort` 也可能恒为零。记录独立的接触观测及其时间戳，并用量块和空抓分别验证。单凭夹爪宽度及占位 effort 无法确认夹持力或双指接触。[上游夹爪状态发布实现](https://github.com/frankarobotics/franka_ros2/blob/3b50164eabbe2d461baca007bbbbe03c024387bd/franka_gripper/src/gripper_action_server.cpp#L237-L254)
- [ ] 每条 FJT 都须通过维度、起点、FCI、TCP 围栏和全程碰撞复核。首上机档上限为 FCI 硬限的速度 15%、加速度 15%、Jerk 10%，起点容差 0.015 rad。载荷落座和双指接触必须有实测支持，停止后核对控制器确认及连续静止反馈。
- [ ] 在两个独立且空闲的本地 DDS 域运行记录和回放。留存 bag、审计 JSON、编译图、恢复报告及累计 M6 裁判结果，核对回放域没有控制器并检查指令发送计数。

```bash
cd /workspace/ros2_ws
colcon test --return-code-on-test-failure
colcon test-result --verbose
ros2 run dualarm_recovery_bringup panda_bag_audit \
  --output /workspace/out/rosbag_audit.json --record-domain 76 --replay-domain 77
```

## 4. 现场人工放行

- [ ] 集成负责人完成现场风险评估，核对厂商手册规定的停机、使能和故障复位流程，确认人员可操作急停、运动区域清空、工装紧固。由在场人员验证停机装置和载荷保护措施。[Franka Hand 安全说明](https://download.franka.de/documents/220010_Product%20Manual%20Franka%20Hand_1.0_EN.pdf#page=8)
- [ ] 比对部署文件、实物标定和现场只读反馈，先核对单臂，再核对双臂。离线审计、两臂归属、急停、实时通信、限幅或抓力验证任一项缺少证据，即保留未激活状态并记录原因。
- [ ] 记录现场人工验证的时间、操作员、使用的版本、每次激活和停机结果，将实物测量与本仓库的 mock／离线数据分别归档。
