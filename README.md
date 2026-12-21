# MiniDuck · Bipedal locomotion and sim-to-real

**Jiale Shen · 沈佳乐**　/　MuJoCo · PPO · ONNX · 10-DoF control

I led gait training and simulation evaluation for a small biped. Here’s how I traced a fall to a terrain transition, tested a controller change against the same failure, and found where simulation stopped predicting hardware.

[同种子跌倒对照 ↗](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#v103-compared)　·　[项目主页与完整录像](https://3535348582-prog.github.io/miniduck-simulation/)　·　[本地复算](#本地验证)　·　[M145 步态评测](docs/field-notes.md#m145)　·　[English notes](docs/field-notes.md)

在仓库根目录运行 `python run_sim.py check`，只用 Python 标准库就能核验地图、录像与评测摘要。[控制器源码](#代码导航)和[两条轨迹的对照脚本](tools/compare_recovery.py)可单独查看。

## 一次跌倒，两个控制器

种子 `619012`。机器鸭走到 A1 谷底，旧版继续前倾，**187.98 秒**时跌倒。我冻结步态网络，修改了跨越坡段交界时选择速度和步频的逻辑。相同地图和初始种子下，新版通过了这段谷底，随后走完 16 段坡和两个必经坑。

[![同一时刻的机身倾角，V100 为 76.6 度，V103 为 39.2 度](docs/assets/tilt-619012.svg)](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#v103-compared)

**控制器如何决定要不要介入？** 在已知地图的候选交界处，先检查足下及前方的地形高度。随后复制当前物理状态，将足底与地面滑动摩擦系数分别缩放至基准的 90%、92%、100%，在三个独立的 MuJoCo 环境里预演同一条候选指令。只有三次都满足前进距离、横向位置和倾角条件，控制器才短暂采用这条指令。

这次在 **186.60 秒**选中了 0.032 m/s、0.88 倍步频。图中倾角指机身竖轴与世界竖轴的夹角。两条线取自同步的 76 帧，没有对曲线平滑或拉伸时间轴。

[地形与指令筛选](work/steel_will_support_20261204/controllers/run_wave_v101_transition_bridges.py) · [物理预演](work/steel_will_support_20261204/tools/transition_forecast.py) · [V103 触发条件](work/steel_will_support_20261204/controllers/run_wave_v103_selective_recovery.py) · [逐次事件记录](results/steel-will-20261204-three-recovery/acceptance.json)

### 如何知道修复有没有破坏原先能走的情况？

我用同一个 V103 配置重跑三个已知跌倒案例，同时保留一个原先就能通过的对照。每次都从起点开始，清空路线记忆。

| 种子 | V100 | V103 整程结果 | 复查重点 |
| --- | --- | --- | --- |
| 619002 | 755.58 s 跌倒 | 1254.86 s 通过 | 下坡接平地及平台 |
| 619012 | 187.98 s 跌倒 | 1246.72 s 通过 | 谷底和坡顶 |
| 619013 | 1094.24 s 跌倒 | 1235.16 s 通过 | 轨迹在更早的 A3 已发生变化 |
| 619011 | 1246.52 s 通过 | 1246.52 s 通过 | 未触发接管，六组轨迹数组逐元素一致 |

早期修订曾让对照组退化，我因此收窄了触发条件。以上是固定地图上的定向复测。作为参照，V100 在另一批三个新种子中只通过一场。[原始失败记录](results/steel-will-20261204-full/) · [修复记录和限制](results/steel-will-20261204-three-recovery/)

## 从训练到实机

我负责仿真训练、奖励设计、策略筛选和故障回放，也参与装配、焊接、零位标定和实机联调。M145 是我为小组仿真提交训练的策略。两米实机竞速用的是课程提供的 `Duck.zip`。

| 实验 | 结果 | 我如何解读 |
| --- | --- | --- |
| M145 · 六方向仿真 | 开发集 **783/816** 满足完整步态要求 | 在相同用例上比 M136 新增 80 次通过，损失 15 次。部分用例重复用作对照。 |
| M145 · 新扰动 | **60 次未倒，33 次步态合格** | 40 次平移中有 20 次横偏超过 5 cm。只统计摔倒会漏掉这类失败。 |
| 团队实机 · 2 m 直道 | 正面前进，助教计时 **27 秒多** | 我和队友调整了舵机参数与起始姿态。几项参数同时变化，没有单独测出各自贡献。 |

一次 S4 实机失败中，我用相同的关节目标在 MuJoCo 回放。卸力请求发出前，实机与回放的俯仰角已相差 **23.93°**。这改变了我排查故障的顺序。先对齐支撑腿受力、另一只脚离地和机身前倾的时刻，再检查保护触发记录。

[M145 的训练与配对评测](docs/field-notes.md#m145) · [实机故障与验证边界](docs/field-notes.md#hardware) · [早期 V103 实验分支](https://github.com/3535348582-prog/miniduck-simulation/tree/method/pc-wifi-v103)

## 模拟测距和封闭迷宫

[![MuJoCo 迷宫里最后一段 10° 下坡，点击观看完整录像](docs/assets/maze-105391.gif)](https://3535348582-prog.github.io/miniduck-simulation/#demo)

上图节选自种子 `105391` 的 10° 下坡。机器人从迷宫中心出发，用模拟测距选路，经六段坡到达出口，停稳后完成庆祝。[3 分 40.56 秒完整录像](https://3535348582-prog.github.io/miniduck-simulation/#demo) · [原始 MP4](docs/assets/miniduck-maze-recovery-1x.mp4?raw=true)

## 仿真成绩

| 评测 | 成绩 | 验收范围 |
| --- | --- | --- |
| 固定 10° 上下坡 | **100/100**，0 摔倒、0 碰撞 | 固定几何与摩擦，独立随机起点。通过样本的停稳用时中位数为 52.46 秒。 |
| 封闭迷宫代表试验 | **3/3**，完整录像种子为 `105391` | 每次依次通过 5°–10° 六段坡并在出口庆祝，停稳用时中位数为 208.50 秒。 |
| V8 封闭迷宫扩大验收 | **11/68**，另有 32 个计划种子缺少可核验的完整结果 | 记录完整六坡、出口和舞后停稳。[逐种子结果](results/downhill-recovery-20261126/v8-maze-verified.json) |

结果来自 MuJoCo 3.6.0 原生仿真。固定单坡和全程迷宫各自采用对应的控制配置与验收条件。[查看代表迷宫试次与固定 10° 批次指标](results/evaluation-summary.json)

## 2026-11-26 坡顶与下坡恢复训练

从 V8 的原生仿真轨迹重建坡顶状态，在同一状态比较保留原动作和两种短时修正动作。训练轻量动作选择器，在独立种子上比较触发时间、跌倒和前进距离。[训练记录、权重、复现命令与 1 倍速对照](results/downhill-recovery-20261126/README.md)

## 代码导航

| 入口 | 内容 |
| --- | --- |
| [center_exit_recovery.py](work/miniduck_fixed_maze/center_exit_recovery.py) | 最终完整迷宫控制器与下坡恢复条件 |
| [center_exit_adaptive.py](work/miniduck_fixed_maze/center_exit_adaptive.py) | 根据坡面、姿态和到达阶段切换控制 |
| [scan_planner.py](work/miniduck_fixed_maze/scan_planner.py) | 模拟测距与局部路径规划 |
| [slope_preview.py](work/miniduck_fixed_maze/slope_preview.py) | 姿态与支撑预测 |
| [map_center_exit.json](work/miniduck_fixed_maze/map_center_exit.json) | 实验场地、出口与 5°–10° 坡段定义 |
| [center_exit_test.py](work/miniduck_fixed_maze/center_exit_test.py) | 地形几何、完整试次与通过判据 |
| [render.py](work/miniduck_fixed_maze/render.py) | 从保存的姿态轨迹生成 1 倍速录像 |
| [run_sim.py](run_sim.py) | 本地检查、迷宫运行和录像入口 |

## 本地验证

使用 Python 3.11 或更高版本。检查公开文件后，安装 NumPy 即可从两次仿真轨迹复算种子 `619012` 的倾角图。整个过程无需 GPU、MuJoCo 或课程包。

```bash
python run_sim.py check
python -m pip install numpy
python tools/compare_recovery.py
```

对照脚本会检查 76 对同步采样点生成的图是否与仓库中的 SVG 一致。使用 `python tools/compare_recovery.py --write check.svg` 可另存图像。

### 在 MuJoCo 重跑跌倒发生的时间段

我从原点重新运行了种子 `619012` 的前 190 秒，覆盖 V100 跌倒的 187.98 秒。重跑的 4,750 行机身与关节位姿、9,500 行步态指令，以及路径和相位，和 V103 完整轨迹的对应前缀逐元素一致。此处只检查复现性，整程判据仍需跑到终点。

以下命令需要匹配的课程环境和获授权的运行资产。请先安装 [依赖](requirements.txt)。`--classroom` 指向含 `training/terrain_course.py` 的课堂目录，`--assets` 指向含 `acceptance_5m.py` 和冻结权重的匹配运行目录。选用尚未创建的输出路径。

```bash
mkdir -p runs
python work/steel_will_support_20261204/reproduce_support.py \
  --classroom /path/to/miniducktraining_classroom \
  --assets /path/to/miniduck_native_gate_20261123 \
  --recipe work/steel_will_support_20261204/recipe-v103.json \
  --seed 619012 --horizon 190 --out runs/v103-619012-190s
python tools/compare_recovery.py --replay runs/v103-619012-190s
```

重跑检查先比对权重、地图和执行程序的 SHA-256，再检查四组数组。若数值不同，脚本会定位首个不同的采样行。跨平台浮点差异也可能影响逐元素比较。[完整路线验收说明](results/steel-will-20261204-three-recovery/)

### 从零训练试跑

在匹配的 Linux GPU 课堂环境中，可用下列命令复跑从随机初始化开始的 **2,048 万步 PPO 试验**。[训练配置](configs/ppo-probe-20m.json)记录了环境数、学习率调度、网络层和随机种子。先在本仓库根目录执行，再切换到已配置的课堂目录。

```bash
project_dir="$PWD"
cd /path/to/miniducktraining_classroom
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest OPENBLAS_NUM_THREADS=1
python miniduck.py train --output "$project_dir/runs/ppo-probe-20m" \
  --config "$project_dir/configs/ppo-probe-20m.json" --seed 20261028
```

试跑用于比较基础步态。完整迷宫录像使用后续筛选的冻结策略和下方的部署控制流程。

### 完整迷宫复跑

完整场地复跑使用经验证的 **Python 3.13**、[依赖版本](requirements.txt)和两类获得授权的本地输入。`--classroom` 指向完整的匹配课堂环境，含运行时策略加载器、场景 XML 及其引用的模型、网格和材质。`--runtime-assets` 指向含 `models/duck_initial/slope6_ppo_p3_128k.npz` 与 `models/duck_initial/accepted_6deg_final.json` 的本地目录。这里演示所用的策略、策略契约和课堂资产由获授权的项目交付环境提供。请按课堂环境的说明配置依赖，使用匹配的权重、接口和场景版本。

```bash
python -m pip install -r requirements.txt
python run_sim.py maze --classroom path/to/classroom --runtime-assets path/to/runtime-assets --out runs/maze --seeds 105391
python run_sim.py render --classroom path/to/classroom --runtime-assets path/to/runtime-assets --run runs/maze --seed 105391
```

重复运行时使用新的输出目录。`report.json` 保存每个试次的判定，`center_exit_105391.npz` 保存原生仿真姿态，`center_exit_105391_1x.mp4` 是生成的等速录像。视频渲染需要可用的 OpenGL 环境，可通过 `MINIDUCK_FONT` 指定支持中文的字体文件。

## 来源

项目参考 Open Duck 的训练与运行时设计，仿真使用 MuJoCo。课堂场景、模型和第三方工具各自沿用原来源许可。仓库公开展示项目控制代码、迷宫参数、评测摘要和最终录像。[Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground) · [Open Duck Mini Runtime](https://github.com/apirrone/Open_Duck_Mini_Runtime) · [MuJoCo](https://github.com/google-deepmind/mujoco)
