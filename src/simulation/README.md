# Flexiv 仿真与 UArm 遥操作

本目录提供 Rizon4 + Grav 单臂仿真、UArm 串口遥操作，以及安装在 STEP
立柱底座上的双臂场景。首次使用先看[根目录快速开始](../../README.md)。
双臂的坐标、默认姿态和网格再生成见 [DUAL_FLEXIV.md](DUAL_FLEXIV.md)。

![双臂装配](../../pics/flexiv-dual-arm.png)

## 运行目录与环境

以下命令均从本目录执行：

```bash
# 从仓库根目录执行
conda activate uarm
cd src/simulation
```

`uarm` 是当前已有环境的名称；使用其他环境时，激活自己的环境即可。
仿真参考环境为 Python 3.10、PyTorch 2.8.0、SAPIEN 3.0.1、Gymnasium 0.29.1、
PySerial 3.5。完整依赖见根目录 [requirements.txt](../../requirements.txt)。

本仓库内的 `mani_skill` 包含新增的机器人注册、控制器和场景，运行时应加载本地代码：

```bash
python -c "import mani_skill; print(mani_skill.__file__)"
```

输出应指向本仓库的 `src/simulation/mani_skill/__init__.py`。
若指向 `site-packages`，先检查当前目录和解释器。

| 运行方式 | 串口硬件 | Vulkan/GPU |
| --- | --- | --- |
| 单臂静态查看 | 不需要 | 需要 |
| 单臂 UArm 遥操作 | 需要 8 通道 UArm | 需要 |
| 双臂窗口查看 | 不需要 | 需要 |
| 双臂 `--headless`，不加 `--output` | 不需要 | 不需要 |
| 双臂 `--headless --output …` | 不需要 | 需要 |
| 下文的 CPU 单元测试 | 不需要 | 不需要 |

这些仿真脚本直接使用 Python 和串口，不需要启动 ROS。现有机器人和底座网格已随代码保存，
仿真运行时不需要 xacro、gmsh、原始 STP 或 Flexiv RDK；真机依赖见下文。

## 单臂查看

```bash
python static_robot_viewer.py --robot flexiv_rizon4 --pose home
# 指定运行时长
python static_robot_viewer.py --robot flexiv_rizon4 --pose home --duration 10
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--robot` / `-r` | `so100` | 使用 Flexiv 时显式传 `flexiv_rizon4` |
| `--scene` / `-s` | `Empty-v1` | 场景 ID |
| `--pose` / `-p` | `default` | Flexiv 使用 `default` 或 `home` |
| `--duration` / `-d` | 不限时 | 运行秒数；也可 Ctrl+C 退出 |

当前 Flexiv 单臂的 rest/home 都使用官方初始关节姿态，Grav 初始张开。
静态查看器用于显示姿态，不读取 UArm，也不执行持续物理运动。

## UArm → 单臂 Rizon4

### 启动与手动标定

```bash
python dual_teleop_sim.py --scene Empty-v1 \
  --left-port /dev/ttyUSB0 --right-port /dev/ttyUSB1
```

按以下顺序操作：

1. 程序打开串口、发送舵机初始化/解锁命令，并启动仿真。
2. 等待阶段只刷新窗口，不施加遥操作动作或推进物理步。
3. 将 UArm 摆到舒服、便于继续移动的参考姿态，松开扳机并保持不动。
4. 在**启动程序的终端按 Enter**，采集全部 8 个通道的参考角度。
5. 看到 `Calibration complete; teleoperation active` 后开始跟随。

标定必须完整读取所有通道；任一通道失败都不会提交零位或开始跟随。
按 Enter 可以重试。已经标定后再按 Enter 保留现有零位，重新标定需重启程序。
输入 `q` 后回车或按 Ctrl+C 退出。终端输入关闭时程序也会退出，因此需要交互式终端。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--robot` / `-r` | `so100` | Flexiv 为 `flexiv_rizon4` |
| `--scene` / `-s` | `ReplicaCAD_SceneManipulation-v1` | 首次使用建议显式指定 `Empty-v1` |
| `--serial-port` | `/dev/ttyUSB0` | Zhonglin 串口设备，代码波特率为 115200 |
| `--rate` | `50.0` | 目标循环频率，单位 Hz；实际速度受串口往返和渲染耗时限制 |

### 关节映射

Rizon4 使用 **7 个机械臂通道 + 1 个独立夹爪通道**，不复用第七轴控制夹爪。

| 舵机 ID | 仿真关节 | 偏移方向 |
| --- | --- | --- |
| `000` | `joint1` | 正向 |
| `001` | `joint2` | 反向 |
| `002` | `joint3` | 正向 |
| `003` | `joint4` | 正向 |
| `004` | `joint5` | 正向 |
| `005` | `joint6` | 正向 |
| `006` | `joint7` | 正向 |
| `007` | Grav 扳机开合切换 | 见下文 |

映射在 `teleop_sim.py` 的 `convert_pose_to_action` 中：

```text
UArm 偏移 = 当前角度 − 手动标定角度
仿真目标 = 仿真初始关节角 + [1, -1, 1, 1, 1, 1, 1] × UArm 偏移
```

机械臂目标角度使用弧度，并裁剪到 URDF 关节范围。
因此 UArm 与仿真臂不必具有相同的启动零位；标定姿态对应仿真初始姿态。
这属于关节空间相对映射，并未实现 UArm 末端位姿到 Rizon4 的笛卡尔空间映射。

### Grav 扳机逻辑

| 操作 | 结果 |
| --- | --- |
| 标定完成 | 夹爪保持初始张开 |
| 相对标定角度达到 `≤ −40°` | 切换一次张开/闭合 |
| 持续按住 | 不重复触发 |
| 松回 `≥ −30°` | 允许下一次按压触发，夹爪状态保持 |
| 再次按到 `≤ −40°` | 再次切换开合 |

阈值位于 `teleop_sim.py` 的 `TRIGGER_PRESS_ANGLE` 和 `TRIGGER_RELEASE_ANGLE`。
当前遥操作发送全开/全闭指令，不按扳机深度连续调节开口。
标定时应松开扳机，因为阈值相对于标定角度计算。

### 在 ReplicaCAD 中运行

已有场景资源时可使用：

```bash
python replicacad_robot_viewer.py --robot flexiv_rizon4
python teleop_sim.py --robot flexiv_rizon4 --scene ReplicaCAD_SceneManipulation-v1 --serial-port /dev/ttyUSB0
```

ReplicaCAD 数据独立于仓库内机器人网格。缺少场景资源时先使用 `Empty-v1`，
不要把场景资源缺失当作 Rizon4 模型加载失败。

## 双 UArm → 双臂 Rizon4

```bash
python dual_teleop_sim.py --scene FlexivDualArm-v1 \
  --left-port /dev/ttyUSB0 --right-port /dev/ttyUSB1
```

两套主臂各占一个 USB 串口，每套均读取 `000–007` 共 8 个通道，波特率 115200。
左右按机器人自身定义：左主臂控制 `flexiv_rizon4-0`（世界 +Y），右主臂控制
`flexiv_rizon4-1`（世界 -Y）。端口对应反了时交换命令行端口参数。

1. 将两侧主臂摆到各自参考姿态，松开两侧扳机，保持不动。
2. 在启动终端按 Enter，分别采集两侧全部通道的参考角度。
3. 两侧都标定成功后开始跟随；未全部成功时不推进物理仿真。
4. 某侧标定失败可再次按 Enter 重试，已成功的一侧保留参考角度。
5. 运行中输入 `r` 后回车会重新标定两侧；重新标定期间暂停物理步进，等待两侧新姿态后恢复跟随。
6. 输入 `q` 后回车或 Ctrl+C 退出；串口运行异常会停止跟随并退出。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--scene` / `-s` | `FlexivDualArm-v1` | 直接传给环境创建；场景需支持两台 Rizon4 |
| `--left-port` | `/dev/ttyUSB0` | 左主臂串口 |
| `--right-port` | `/dev/ttyUSB1` | 右主臂串口 |
| `--rate` | `50` | 串口采集与物理控制循环的目标频率（Hz）；实际频率受串口、仿真步进和调度耗时影响 |
| `--render-rate` | `30` | 窗口渲染目标频率（Hz）；设为 `0` 关闭渲染 |
| `--mapping-mode` | `joint` | 与单臂一致的关节偏移映射；`single-world` 为可选末端映射 |
| `--max-joint-speed` | `0` | 最大关节目标变化速度（rad/s）；`0` 关闭限速，夹爪不受影响 |
| `--debug-angles` / `--no-debug-angles` | 关闭 | 开启后约每秒输出左右角度、实际采集频率和丢包数 |
| `--headless` | 关闭 | 无窗口 CPU 仿真，仍需串口及交互式终端 |

空场景可直接运行：

```bash
python teleop_sim.py --robot flexiv_rizon4 --scene Empty-v1 --serial-port /dev/ttyUSB0
```

`Empty-v1` 对双 Rizon4 保留现有左右安装方向和初始关节姿态，只显示地面与机械臂，
不加载立柱。单臂调用仍保持原有行为。
`--scene` 的使用方式与单臂相同，但其他单臂专用场景不一定支持双机器人。
两侧都标定后，控制循环按 `--rate` 持续调用 `env.step`；串口有新姿态时更新目标，
没有新姿态时保持并推进上一目标。`--max-joint-speed` 大于 0 时，关节目标以该速度上限
逐步逼近，默认关闭；每步限速使用 `1 / --rate` 秒作为 `dt`。每步的仿真时长仍由场景的
`control_freq` 决定，`--rate` 不修改物理步长。串口各自在后台采集，仿真留在主线程，
渲染按 `--render-rate` 单独调度。左右参考角度、仿真初始角度和夹爪状态互相独立。
输入 `r` 后会清空旧姿态和旧消费版本，暂停 `env.step`，重新完成两侧 8 通道校准；
只有两侧都发布当前校准周期的新姿态后才恢复跟随。输入 `q` 后回车或 Ctrl+C 退出。
串口波特率为 115200，按 `#nnnPdddd!` 帧结束符同步读取，并在有限 deadline 内等待目标通道。
PWM `500–2500` 对应标称 `270°` 换算范围；读取校验接受 `350–2650`，为机械超程留余量；
扳机 ≤−40° 时按压切换夹爪，≥−30° 时释放重新使能，夹爪动作关闭 −1、打开 +1。
短暂的单通道读取错误会沿用该通道上一有效角度并计数；连续 10 帧存在读取错误或串口异常时停止。
校准要求 8 个通道全部有效后才提交参考角度。控制器为 `pd_joint_pos`，
默认静/动摩擦系数均为 10、恢复系数为 0。相机与查看器 shader 继续使用双臂场景配置。

默认 `--mapping-mode joint` 与 `teleop_sim.py` 的策略相同：

```text
主臂偏移 = 当前角度 − 标定角度
从臂目标 = 该侧仿真初始关节角 + 方向 × 比例 × 主臂对应通道偏移
```

每侧分别做关节范围裁剪，独立处理夹爪按压切换。不会自动用逆运动学改变其他关节。
输入映射集中在 `dual_teleop_sim.py` 顶部的 `ARM_MAPPING["left"/"right"]`：
`servo_indices` 指定仿真 joint1–joint7 分别读取哪个主臂通道（0–6），
`joint_signs` 指定各仿真关节方向，`joint_scales` 指定比例。
左右均按通道顺序对应，方向沿用单臂 `[1,-1,1,1,1,1,1]`。
排查时使用关节编号 0–6，对应 URDF 的 joint1–joint7。墙装后的具体调整应逐关节验证，
不能仅凭末端“上下变左右”就判断需要交换哪两个通道。
安装坐标和准备姿态的区别、逐关节排查步骤见 [DUAL_FLEXIV.md](DUAL_FLEXIV.md)。

使用 `--debug-angles` 时，约每秒输出一次状态；数组位置 0–7 对应舵机 000–007：

```text
[left | 49.8 Hz | drop=0] Angles(deg): [ ... ]
[right | 49.7 Hz | drop=0] Angles(deg): [ ... ]
```

默认关闭调试输出；需要诊断时显式启用：

```bash
python dual_teleop_sim.py --scene Empty-v1 --left-port /dev/ttyUSB0 --right-port /dev/ttyUSB1 --debug-angles
```

可显式选择 `--mapping-mode single-world`，复现直立单臂参考的 TCP 世界坐标位移与旋转。
这属于额外的 FK/IK 策略，不是默认关节映射，也不能用于判断原始通道是否正确。
它保持侧装位姿，但可能联动多个关节；目标不可达或超出关节限位时保持该侧上一目标并警告。
它不包含碰撞路径规划，也没有对真实 UArm 的几何参数做标定。

### 真机运行

入口 [dual_teleop_real.py](dual_teleop_real.py) 仅支持 Linux，使用两套 UArm 控制两台 Rizon4。
Windows 不支持该真机入口。Linux / Python 3.10 的最小依赖如下，无需安装仿真依赖、GPU 或 ROS：

```bash
python -m pip install numpy==1.26.4 pyserial==3.5 flexivrdk==1.9.3
```

该 RDK 版本对应机器人软件 v3.11.2；入口严格检查版本，不支持 RDK 2.x。
目标 Linux 还须满足 1.9.3 wheel 的 Python 版本、CPU 架构及 glibc 要求；
若 pip 提示无匹配包，应使用匹配环境，不应直接升级到 RDK 2.x。
以下命令仍从 `src/simulation` 执行。

| 启动前准备 | 要求 |
| --- | --- |
| 机器人 | 人工将两台机器人准备为 Operational、IDLE，排除故障；核对网络可达及左右序列号。程序不调用 `Robot.Enable` 或 `ClearFault` |
| 主臂串口 | 左右必须是不同设备，波特率 115200；优先使用 `/dev/serial/by-id/` 的稳定路径，但设备不保证提供唯一 ID，可改用 `/dev/serial/by-path/` 或现场 udev 规则 |
| 串口权限 | 用 `ls -l` 检查实际设备节点的所属组与权限，按现场组授权当前用户，组变更后重新登录；不要 `chmod 777`，也不要用 `sudo` 运行控制程序 |
| UArm 支撑 | 启动前扶稳或支撑两台 UArm；程序打开串口时会向 8 个舵机发送 `PULK` 解锁命令，舵机解锁后可能因重力下落 |
| GN01 设备 | 使用 Flexiv Elements → Settings → Device 中的完整、精确设备名，两侧分别填写；夹爪控制默认开启，名称必填 |
| Tool / 负载 | 现场正确配置实际工具与负载；Tool 名默认沿用该侧夹爪设备名，不同名时显式传 `--left-tool-name` / `--right-tool-name`，程序在 IDLE 中切换 |

程序先只读检查两台机器人，再打开并初始化/解锁主臂。夹爪设置先读取 `params().name`：
已启用同名设备则复用，异名则拒绝；空名称才尝试 `Enable` 并复核，不自动 `Disable`。
未启用夹爪时首次 `params()` 的实际行为尚未在硬件验证，若异常需现场人工确认配置，
程序不会吞掉异常继续运行。
若一侧 UArm 已完成初始化而另一侧串口打开或初始化失败，前一侧可能已经解锁；排查期间继续扶稳两台主臂。
程序退出、启动失败或运行故障后只关闭串口，不会恢复 UArm 舵机力矩。退出后先安全放置主臂，
再按现场设备流程确认如何重新锁定或断电；不要假设程序已恢复力矩。

将下例的序列号、串口路径、设备名和 Tool 名替换为现场值；Tool 与设备同名时可省略最后两个参数：

```bash
python dual_teleop_real.py \
  --left-robot-sn "LEFT_RIZON4_SERIAL_NUMBER" \
  --right-robot-sn "RIGHT_RIZON4_SERIAL_NUMBER" \
  --left-port /dev/serial/by-id/LEFT_UARM_ID \
  --right-port /dev/serial/by-id/RIGHT_UARM_ID \
  --left-gripper-name "LEFT_GN01_DEVICE_NAME" \
  --right-gripper-name "RIGHT_GN01_DEVICE_NAME" \
  --left-tool-name "LEFT_CONFIGURED_TOOL_NAME" \
  --right-tool-name "RIGHT_CONFIGURED_TOOL_NAME"
```

#### 同步采集 LeRobot 数据（头部 D435i + 双腕部 D405）

在同一个已安装遥操作、Flexiv RDK、LeRobot 和 `pyrealsense2` 的环境里运行；先列出相机型号与序列号，再把对应序列号填入启动命令：

```bash
python lerobot_recording.py
```

本套设备布局为 D435i 用作头部/全局相机，两台 D405 分别安装在左、右手腕。启动示例（序列号、机器人和串口参数均替换为现场值）：

```bash
python dual_teleop_real.py \
  --left-robot-sn "LEFT_RIZON4_SERIAL_NUMBER" \
  --right-robot-sn "RIGHT_RIZON4_SERIAL_NUMBER" \
  --left-port /dev/serial/by-id/LEFT_UARM_ID \
  --right-port /dev/serial/by-id/RIGHT_UARM_ID \
  --left-gripper-name "LEFT_GN01_DEVICE_NAME" \
  --right-gripper-name "RIGHT_GN01_DEVICE_NAME" \
  --record-dataset \
  --camera-top-serial "HEAD_D435I_SERIAL" \
  --camera-left-wrist-serial "LEFT_D405_SERIAL" \
  --camera-right-wrist-serial "RIGHT_D405_SERIAL" \
  --dataset-root ./datasets/flexiv_dual_rizon4 \
  --repo-id local/flexiv_dual_rizon4 \
  --task "Pick up the object and place it in the tray" \
  --record-fps 30 --camera-fps 30 --camera-width 640 --camera-height 480
```

数据集和三台相机会在连接/初始化遥操作硬件之前完成启动检查。完成现有的双臂标定、夹爪/Tool 设置及最终确认后，在运行终端输入以下命令并按 Enter：

| 输入 | 行为 |
| --- | --- |
| `s` | 开始一个 episode |
| `e` | 保存当前 episode；不足 2 帧时自动丢弃 |
| `d` | 丢弃当前 episode |
| `q` | 保存当前 episode 后停止遥操作 |
| Ctrl+C / 故障 | 丢弃尚未完成的 episode；此前已保存的 episode 保留 |

**退出后追采**：用 `e` 保存，等出现 `Episode saved`，输入 `q` 并等待程序完全退出。
下次在同一工作目录运行上一次的完整采集命令，只把 `--record-dataset` 改为
`--record-dataset --resume`。保持原来的 `--dataset-root`、`--repo-id`、
录制帧率、分辨率、夹爪配置和相机左右顺序。例如原数据是 5 Hz，就继续使用 `--record-fps 5`。
看到 `Resuming 20 saved episodes` 表示已有 20 条；重新完成标定和确认后，输入 `s` 开始第 21 条。

新建目录不要加 `--resume`；已有目录不加该参数会拒绝启动。上一次只创建了
`meta/info.json`、尚无轨迹的目录也可用 `--resume` 从第 1 条开始。
追采仅追加新轨迹，不恢复未保存的半条轨迹。不要同时启动两个进程写同一个目录；
若断电或强制结束后元数据不完整，请先备份检查，不要删除原目录。

每帧包含 `observation.state`、`action`、`task` 和 `observation.images.top`、`observation.images.wrist_left`、`observation.images.wrist_right` 三路 RGB 视频。默认 state/action 为左右臂各 7 个关节位置及各 1 个夹爪宽度（共 16 维）；使用 `--no-grippers` 时为 14 维。动作记录的是遥操作目标关节角和夹爪开合目标，state 是采样时读取的机器人实测关节角及夹爪宽度。目录是本地数据集；先完成采集与质量检查，再按 π0.5 数据准备要求转换/上传，不要把本地 `repo-id` 误认为已上传 Hugging Face。

如要调整相机/采样参数，可用 `--record-fps`、`--camera-fps`、`--camera-width`、`--camera-height`、`--max-camera-age` 和 `--max-camera-skew`。录制频率不能高于相机 FPS（默认均为 30 Hz）；任何相机掉帧过旧、三路采集时间差过大、视频写入队列溢出或编码失败都会中断遥操作，避免静默生成错位数据。首次请先用短 episode 检查三路画面、关节方向、夹爪数值和保存结果。

`--no-grippers` 同时跳过本入口的夹爪与 Tool 设置，此时 Tool 名参数不会执行
`Tool.Switch`；现场仍须手动配置实际工具/负载，不表示移除了物理夹爪。
该选项下可省略夹爪名称，且不能与 `--init-grippers` 同用。

| 顺序 | 操作与程序行为 |
| --- | --- |
| 1. 标定 | 两侧 UArm 放到参考姿态、松开扳机并保持不动，在启动终端按 Enter；两侧完整读取 8 通道后一起提交零点 |
| 2. 设置夹爪 / Tool | 程序保持机器人 IDLE，依次完成夹爪与 Tool 设置；默认不执行夹爪初始化 |
| 3. 可选初始化 | 仅传入 `--init-grippers` 时请求初始化；每侧收到提示后，人工等该侧初始化完成再按 Enter，之后处理另一侧 |
| 4. 最终确认 | 两侧 UArm 回到原标定零点、松开扳机并保持不动；检查工作空间后再次按 Enter。不会静默重新归零 |
| 5. 开始跟随 | 只接受最终确认后开始读取的新帧，检查零点与扳机，再读取两侧从臂实测关节基准，依次切到 `NRT_JOINT_POSITION`；首目标还需通过位置检查 |
| 6. 退出 / 故障 | `q` 或 `quit` 后 Enter、Ctrl+C、SIGTERM、标准输入 EOF 均触发停止清理；故障退出后排查原因，重启并重新标定 |

前 7 通道按关节空间相对映射：
`目标 = 启动实测基准 + [1,-1,1,1,1,1,1] × 主臂相对标定偏移`，不使用 IK。
每关节相对偏移默认裁剪至 ±1 rad，再按 RDK 实机与 Rizon4 URDF 绝对限位的交集裁剪。
第 8 通道相对标定角度 `≤ −40°` 时切换一次开合，持续按住不重复，
松回 `≥ −30°` 才允许再次触发。启动不自动张爪；首次按压请求闭合，之后交替开合。
首次使用应清空工作空间、保持低速并逐关节核对真实方向。夹爪默认请求速度为 `0.05 m/s`、夹持力为 `20 N`，按 GN01 `params()` 返回范围限幅。

真机入口不支持标定失败后按 Enter 重试，也不支持运行中输入 `r` 重标定；失败或需要重新标定时应退出并重启程序。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--left-robot-sn` / `--right-robot-sn` | 必填 | 左右 Rizon4 序列号，去除首尾空白后必须不同 |
| `--left-port` / `--right-port` | `/dev/ttyUSB0` / `/dev/ttyUSB1` | 建议显式替换为稳定路径 |
| `--left-gripper-name` / `--right-gripper-name` | 夹爪控制开启时必填 | 两侧 GN01 的完整设备名 |
| `--left-tool-name` / `--right-tool-name` | 默认沿用同侧夹爪名 | 两侧已配置的 Tool 名 |
| `--rate` | 50 Hz | 关节目标下发频率，允许 0.1–100 Hz |
| `--leader-rate` | 50 Hz | 每侧完整 8 通道采集目标频率，允许 0.1–100 Hz |
| `--serial-timeout` | 0.025 s | 每个舵机查询的截止时间，并非整帧超时 |
| `--sample-timeout` | 0.25 s | 样本有效期，从整帧开始读取时计龄，保守反映最旧关节 |
| `--first-sample-timeout` | 2 s | 等待两侧标定帧或最终确认后的启动新帧 |
| `--max-sample-skew` | 0.1 s | 左右样本采集起始时间的最大差值 |
| `--start-tolerance` | 0.05 rad | 启动时主臂前 7 通道零点容差，以及首目标与从臂基准、当前位置的容差 |
| `--max-joint-step` | 0.35 rad | 连续接受的新帧之间，前 7 通道任一关节的最大偏移跳变；重复帧不重复判定跳变，低控制频率等待时按最多 20 ms 的采样轮询粒度检查 |
| `--max-joint-offset` | 1 rad | 每关节相对启动基准的偏移限幅 |
| `--max-joint-velocity` | 0.5 rad/s | 传给 RDK 的速度上限，同时受机器人/URDF 上限约束 |
| `--max-joint-acceleration` | 1 rad/s² | 传给 RDK 的加速度上限 |
| `--no-grippers` | 不传，夹爪控制开启 | 传入后跳过夹爪和 Tool 设置 |
| `--init-grippers` | 关闭 | 显式请求 GN01 初始化；与 `--no-grippers` 冲突 |
| `--debug-angles` | 关闭 | 开启后每侧约每秒输出一次相对标定零点的偏移角（deg） |

所有数值参数须为有限正数。采集和下发独立调度，50 Hz 是目标而非保证：
串口顺序查询 8 通道，PRAD 查询没有固定休眠；仅初始化命令保留原有 8 ms
`Event.wait` 发送间隔。两侧关节目标全部验证后，先依次下发两臂关节命令，再处理夹爪。
SDK 调用保留在同一主线程；有效期内允许复用样本并重复发送目标，
`SendJointPosition` 的重复调用会在线重规划，实际跟随效果需现场验证。

样本过期、左右时间差超限、序号/时间倒退、非法数据、关节偏移跳变、串口断连/超时，
或任一机器人故障、失去 Operational/预期模式时，均停止整套遥操作，不自动恢复。
协议按 `!` 完整帧及通道匹配，但没有 request ID；超时后退出、不自动重试，
仍无法完全排除迟到的同通道回复被下一次查询接收这一协议边界。
目标限幅、超周期及耗时 SDK 调用告警限频；运行中约每 5 秒输出 `[STATS]`，
包含实际控制 Hz、两侧采集 Hz、样本年龄和该统计窗口的超周期次数 `overruns`。

必须满足 `1 / --leader-rate < --sample-timeout`。低频控制等待按最多 20 ms 分片检查退出、状态与样本及关节跳变；耗时 SDK 调用仍可能延迟这些检查。
退出时依次尽力调用已参与切模机器人的 `Robot.Stop()`，随后清理夹爪与串口。
两台机器人的停止调用不是同时执行；若第一侧调用阻塞，第二侧的停止会延后。
紧急情况下使用现场硬件急停，不要依赖 `q`、Ctrl+C 或程序故障处理代替硬件急停。
RDK 的原生 `Robot.Stop()` 是同步调用，无法保证停止完成期限，
也无法保证两臂同时停稳。此入口不是硬实时控制，没有碰撞检测或路径规划，不能替代硬件急停。

本次 Linux 验证环境为 WSL2 Ubuntu、Python 3.10.12、glibc 2.35，
不属于实体机实时验证，也不代表所有 Linux 环境均受支持。
验证记录：Linux 46 项单元测试通过，独立 Linux PTY / 信号进程验证通过。
这些测试使用模拟串口和模拟 RDK，不验证真实串口响应、RDK 设备配置、Tool/夹爪动作、
机器人运动效果或实体机停止时间。尚未连接真实机器人与主臂测试，上述结果不代表真机验证。
首次实机运行应清空工作空间、确认硬件急停可用，并在低速下逐侧核对关节方向、夹爪动作和停止行为；
完成现场验证前，不要执行有人或有物体靠近的操作任务。
在本目录可运行：

```bash
python -m unittest test_dual_teleop_real
```

该命令需在 Linux 下运行。

### 单 UArm → 单臂 Rizon4 真机

单臂入口面向机器人软件 **v3.11.2**，需使用 Flexiv RDK **1.9.3**。Linux / Python 3.10
环境的最小依赖如下：

```bash
python -m pip install numpy==1.26.4 pyserial==3.5 flexivrdk==1.9.3
```

单臂和双臂真机入口均面向机器人软件 v3.11.2，并严格检查 RDK 1.9.3 版本。
在同一台电脑上使用两种入口时可共用该依赖环境。

```bash
python single_teleop_real.py \
  --robot-sn "RIZON4_SERIAL_NUMBER" \
  --port /dev/serial/by-id/UARM_ID \
  --gripper-name "GN01_DEVICE_NAME" \
  --tool-name "CONFIGURED_TOOL_NAME"
```

`--tool-name` 可省略，默认沿用夹爪设备名。启动前人工确认机器人处于 Operational、
IDLE 且无故障，并支撑 UArm；程序不会启用机器人或清除故障。程序打开主臂串口时会向
8 个通道发送解锁命令。先按 Enter 确认 GN01 活动范围安全并完成夹爪和 Tool 设置；使用
`--init-grippers` 时按提示等待初始化完成。随后摆好 UArm，按 Enter 采集标定角度；
标定后保持 UArm 姿态不动、松开扳机，确认工作空间安全，再按 Enter 开始跟随。运行中输入
`q` 后回车或按 Ctrl+C 退出；串口、样本或机器人状态异常会停止控制。

前 7 个 UArm 通道按 `[1,-1,1,1,1,1,1]` 映射到 Rizon4 关节相对启动基准的角度，
每关节默认偏移限幅 ±1 rad，并受 RDK 与 Rizon4 URDF 关节限位交集约束。第 8 通道
在相对标定角度 ≤−40° 时切换 GN01 开合，松回 ≥−30° 后允许再次触发。夹爪控制默认开启，
需提供 `--gripper-name`；`--no-grippers` 会跳过夹爪和 Tool 设置并关闭扳机控制。
`--init-grippers` 会显式请求 GN01 初始化，且不能与 `--no-grippers` 同用。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--robot-sn` | 必填 | 单台 Rizon4 序列号 |
| `--port` | `/dev/ttyUSB0` | UArm 串口，建议使用稳定设备路径 |
| `--gripper-name` | 开启夹爪控制时必填 | Flexiv Elements 中 GN01 的完整设备名 |
| `--tool-name` | 夹爪设备名 | 已配置的 Tool 名 |
| `--rate` / `--leader-rate` | 50 Hz | 关节目标发送 / 完整 8 通道采集目标频率 |
| `--sample-timeout` | 0.25 s | UArm 样本最大有效期，必须大于 `1 / --leader-rate` |
| `--max-joint-offset` | 1 rad | 相对启动关节基准的单关节偏移限幅 |
| `--max-joint-velocity` / `--max-joint-acceleration` | 0.5 rad/s / 1 rad/s² | RDK 关节速度与加速度上限 |
| `--no-grippers` | 关闭 | 跳过夹爪与 Tool 设置以及扳机控制 |
| `--init-grippers` | 关闭 | 显式请求 GN01 初始化 |
| `--debug-angles` | 关闭 | 约每秒输出相对标定零点的角度 |

该入口使用关节空间相对映射，不执行 IK、碰撞检测或路径规划。控制调用不是硬实时，
RDK `Robot.Stop()` 的完成时间没有保证；紧急情况下使用现场硬件急停。程序退出只关闭
UArm 串口，不恢复舵机力矩。首次实机使用应清空工作空间并逐关节核对方向和停止行为。

## 双臂装配

```bash
python dual_flexiv_viewer.py
python dual_flexiv_viewer.py --duration 10
python dual_flexiv_viewer.py --headless --duration 2
python dual_flexiv_viewer.py --headless --duration 1 --output /tmp/dual_flexiv.png
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--duration` | 窗口不限时 | 运行秒数；无窗口且未指定时为 2 秒 |
| `--headless` | 关闭 | 不打开窗口；不保存图片时关闭渲染器 |
| `--output` | 不保存 | 输出 PNG 路径；即使无窗口也需要 Vulkan/GPU |

环境 ID 为 `FlexivDualArm-v1`。模型为两台 Rizon4 + Grav 和由提供的 STEP 文件
转换的立柱底座。左右均按机器人自身视角定义：**左臂航插向下，右臂向上**。
两个安装盘相距 500 mm，世界坐标 `+X` 向前、`+Y` 向左、`+Z` 向上。

默认准备姿态参照 `reference.jpg` 调整，右腕单独匹配照片的侧倾、关节盖和夹指方向。
单张照片无法唯一还原实机关节角，当前配置是可见构型的近似复现。

原始 STP、参考照片和包含原图的腕部对照图片不随仓库发布；
仓库保留运行必需的转换网格和纯仿真预览。

`dual_flexiv_viewer.py` 持续发送保持姿态的动作，不读取串口；
双 UArm 遥操作使用上文的 `dual_teleop_sim.py`。

### 修改初始姿态

编辑 [assembly.json](mani_skill/assets/scenes/flexiv_dual_arm/assembly.json) 中的
`mounts.left.arm_qpos` 或 `mounts.right.arm_qpos`，按 `joint1–joint7` 填入 **7 个弧度值**，
重启查看器后生效。角度转换示例：

```python
import numpy as np
print(np.deg2rad([0, 30, 0, 90, 0, 45, 0]).tolist())
```

`position` 是安装位置，`quaternion_wxyz` 是安装旋转。
只调整机械臂关节姿态时保留这两个字段，以免改变安装面或航插方向。
重新运行底座转换脚本会恢复脚本中保存的默认姿态，自定义姿态应另行保留。

## Python 控制接口

机器人 ID 为 `flexiv_rizon4`，末端参考坐标系为 `grav_tcp`，距夹爪基座 150 mm。
单臂有 14 个活动关节：7 个机械臂关节、6 个夹爪连杆关节和 1 个虚拟宽度关节。
夹爪由 mimic 控制器统一驱动，所以动作维度小于活动关节数。

| 控制模式 | 每臂动作 | 机械臂部分 | 最后一个分量 |
| --- | --- | --- | --- |
| `pd_joint_pos` | 8 维 | 7 个绝对关节角，弧度 | 夹爪 `[-1, 1]` |
| `pd_joint_delta_pos` | 8 维 | 7 个归一化增量，映射到每步 `[-0.1, 0.1]` rad | 夹爪 `[-1, 1]` |
| `pd_ee_delta_pose` | 7 维 | 归一化的 3 维平移 + 3 维旋转增量 | 夹爪 `[-1, 1]` |

夹爪 `-1` 闭合、`+1` 张开；中间值可用于目标开口控制。
内部虚拟宽度值范围为 `[0, 0.1]`，用于生成连杆角度，不应当作实测指间距离。
控制器的增益和力矩限幅是仿真设置，不代表真实 Grav 的力控接口。

双臂使用两个动作字典条目：

```python
import gymnasium as gym
import mani_skill.envs
from dual_flexiv_viewer import hold_actions

env = gym.make(
    "FlexivDualArm-v1",
    obs_mode="state",
    control_mode="pd_joint_pos",
    sim_backend="cpu",
    render_backend="none",  # 无窗口 CPU 物理；窗口示例见 DUAL_FLEXIV.md
)
try:
    env.reset(seed=0)
    actions = hold_actions(env)  # 仅适用于 pd_joint_pos
    actions["flexiv_rizon4-0"][0] += 0.1  # 左臂第一个关节
    actions["flexiv_rizon4-1"][7] = -1.0  # 右臂夹爪闭合
    for _ in range(40):
        env.step(actions)
finally:
    env.close()
```

`flexiv_rizon4-0` 为左臂，`flexiv_rizon4-1` 为右臂。
每臂的两个手指都带碰撞和摩擦；`agent.is_grasping(actor)` 检查双侧指尖接触力及其方向，
不等同于任务成功判定，也不会自动执行抓取策略。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到 `flexiv_rizon4` 或 `FlexivDualArm-v1` | 从本目录启动，并确认导入的是仓库内的 `mani_skill` |
| 移动 UArm，仿真没有跟随 | 确认已在启动终端按 Enter 并看到标定成功消息；双臂查看器本身不读取 UArm |
| 标定提示某个舵机读取失败 | 检查设备端口、连接和 `000–007` 共 8 个通道；失败时不会使用部分零位启动 |
| 第二关节方向不一致 | Rizon4 的 `001 → joint2` 已反向，方向设置在 `convert_pose_to_action` |
| 扳机不触发 | 松开扳机重新启动并标定，确认偏移达到 −40°，且每次按压后松回 −30° |
| 修改姿态后航插方向也变了 | 只修改 `arm_qpos`；恢复 `position` 和 `quaternion_wxyz` 的安装配置 |
| 点击查看器出现 `get_picture_size("Segmentation")` / `_Map_base::at` | 双臂交互相机已显式使用 `shader_pack="default"`；自定义查看器时保留该设置 |
| 无窗口保存图片仍报 Vulkan/GPU 错误 | `--output` 会启用渲染；只需物理运行时移除 `--output` |
| 串口权限不足 | 检查 `ls -l /dev/ttyUSB*` 及当前用户是否有设备读写权限 |

## 验证与文件位置

```bash
python -m unittest test_dual_flexiv test_flexiv_rizon4 test_teleop_sim test_dual_teleop_sim
# 仅 Linux 下额外运行真机回归测试：
python -m unittest test_dual_teleop_real
```

这些测试使用 CPU 物理和模拟串口/RDK 数据，不会驱动硬件，也不验证实际串口线缆或 GPU 窗口。

| 文件或目录 | 内容 |
| --- | --- |
| [teleop_sim.py](teleop_sim.py) | Zhonglin 串口、手动标定、扳机与关节映射 |
| [dual_teleop_sim.py](dual_teleop_sim.py) | 双 USB 主臂采集、独立标定、双臂动作路由 |
| [single_teleop_real.py](single_teleop_real.py) | 单 UArm 真机关节遥操作、夹爪控制与故障停机 |
| [dual_teleop_real.py](dual_teleop_real.py) | 双 UArm 真机关节遥操作、夹爪控制与故障停机 |
| [test_dual_teleop_real.py](test_dual_teleop_real.py) | 真机入口硬件无关回归测试 |
| [dual_flexiv_viewer.py](dual_flexiv_viewer.py) | 双臂窗口查看、无窗口运行、PNG 输出 |
| [flexiv_rizon4.py](mani_skill/agents/robots/flexiv_rizon4/flexiv_rizon4.py) | Rizon4 + Grav 控制器、关键帧、TCP 与接触检测 |
| [flexiv_dual_arm.py](mani_skill/envs/tasks/flexiv_dual_arm.py) | 双臂环境、底座碰撞、安装与复位 |
| [机器人资产](mani_skill/assets/robots/flexiv_rizon4/README.md) | 官方模型来源、版本、许可证与 URDF 再生成 |
| [底座资产](mani_skill/assets/scenes/flexiv_dual_arm/README.md) | STEP 网格、安装配置与转换脚本 |
| [双臂详细说明](DUAL_FLEXIV.md) | 安装坐标、默认关节角与 CAD 转换命令 |

仿真入口范围为位置控制、关节空间遥操作及单臂运动参考的双臂 TCP 映射，不使用真实 Flexiv RDK 控制；
真机关节遥操作见上文“真机运行”。尚未实现主臂重力补偿、夹持力反馈，真实硬件关节方向需现场验证。
