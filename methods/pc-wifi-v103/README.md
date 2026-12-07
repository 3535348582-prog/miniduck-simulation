# MiniDuck｜V103 电脑键盘控制与复杂地形对齐

[V103 组件下载：底层权重、任务控制器、接训检查点与验收说明](COMPONENTS.md)

**用途：用同一双腿步态在原生 MuJoCo 中练习键盘操控，再让组长验证电脑经 Wi-Fi 送出的指令与实体鸭的传感器。当前不是有动力的真机发行版。** 只复用相邻 V5 目录的板端通信、键盘协议和仿真底座；这个入口不加载 V16/V35，也不会在缺模型时切回它们。

**组员入口：** [从 V103 原生检查点接续训练](training/)；如只做键盘仿真/无动力联调，可用[遥控离线 ZIP](downloads/miniduck-pc-wifi-v103.zip?raw=true)。遥控 ZIP 不是训练包。远端 V5 分支已删除，旧的本地下载不会自动升级。

## 平地直行 W：普通档和接近 5 cm/s 的实验档

**本轮长直行：** 平地小窗松方向键按 **9** 再按住 W。60 秒同条件完整通过由 22/27 提到 26/27，平均 5.10 cm/s；任意步态时刻松键尚未达到 2.5 cm。见[数据、对比视频与组员复现命令](FLAT-ENDURANCE.md)。8 档保留作对照。

**想在平地走得更直：** 打开同一个 `--flat` 小窗，松开方向键按 **8**，再按住 **W**。7 是未经纠偏的快走对照，1 是普通档。35 个 30 秒条件下，8 档最差侧偏从 11.90 cm 降至 7.36 cm，速度仍约 5 cm/s。见[配对结果、失败条件与完整视频](FLAT-STRAIGHT.md)。仅仿真验收；板端仍仅无动力。

在 Windows 运行 `python methods/pc-wifi-v103/keyboard_sim.py --flat`，松开方向键按 **7** 选快走，再持续按 **W**；按 **1** 切回普通档。同一 V103 权重，仅调整纯前进命令。见[逐条件实测与复现方法](FLAT-SPEED.md)。实机尚未验收。

## 新增：10° 俯仰反馈，先在电脑复现

标称条件同样按 W 50 秒再松键，V103 权重未变。原版在 x=0.22 m 附近失稳，新版靠 IMU 俯仰和俯仰变化率在输出端小幅调双踝，到 x=1.925 m，松键后移动 0.91 cm，未触发保护。这里 1.03 m 是规定出口；不是完整地图或组里的真机。评测中的 W 是脚本持续输入。

| 同条件原生物理对照 | 默认停稳版 | 新版（须显式选） |
|---|---:|---:|
| 10° 原 3 个条件 / 另外 4 个条件 / 预留 4 个条件 | 0/3、0/4、0/4 | 1/3、0/4、0/4 |
| 10° 到达下坡起点（x≥0.66 m，不等于走通） | 0/11 | 5/11 |
| 10° 最远 x 的中位数 | 0.219 m | 0.464 m |
| 5° 默认档全坡停车回归 | 7/7 | 不替换默认档 |

新档其余 10 次有 6 次触发持续失稳/跟踪保护、4 次触发航向保护。全部原始记录含当时倾角、关节误差、实际位置和松键位移：[逐次结果](pitch-paired.json)。[10° 改前/改后各一整段，原速录像](v103-10deg-pitch-pair-1x.mp4?raw=true)。视频展示标称条件，不代替这 11 项统计。

从仓库或包的根目录，用同一 Python 运行：
```text
python methods/pc-wifi-v103/keyboard_sim.py --grade 10 --pitch-trim
python methods/pc-wifi-v103/evaluate_pitch.py --out my-pitch-results.json
```
模拟窗口内按空格解锁、等一秒，**持续按 W**。这项反馈只调直行 W，不将 Shift+W/S、转向、横移或自主避障标为已通过。它不读地图、坡角、仿真位置或未来轨迹。松键后沿用原停稳过渡。与实体鸭连通后可加 `--shadow --pitch-trim` 记录板端测到的俯仰及拟发踝修正，不给舵机发目标。归档原证据均保留。

## 1. 当前验证到哪一步

| 试验 | 结果 | 能证明什么 |
|---|---|---|
| 原 V103 在固定地图整程 | [本轮复跑 4/4](full-route-check.json)，每个种子的 16 组轨迹数组逐元素等于[原记录](../../results/steel-will-20261204-three-recovery/) | 规划器、地形观测、预判和步态一起工作。不是单靠键盘或真机的成绩。 |
| V103 原 NPZ 对部署 ONNX | 512 个标准化输入，最大动作绝对差 8.68e-7（门限 1e-5） | 输入相同时，部署步态输出与仿真的原步态一致。 |
| V103 原地图 4 个种子的真实仿真快照 | [每个 32，共 128 帧](trace-parity.json)；观测最大差为零，关节目标最大差 1.35e-7 rad 以内 | 同初态、动作历史和原航向参考下的单步等价，不是手控整程验证。 |
| 原始遥控持续按住 6 秒 | [48 个短程，10 个全项通过](teleop-evidence.json) | W 2/3、S 3/3；A/D、WA/WD、Q/E 没有通过完整门槛。没有把“收到按键”当作“转稳”。 |
| 平地起步接上坡、坡顶、下坡、平地出口 | [18 个试验，含对照](ridge-paired.json) | 5° 不加辅助，3/3 走出坡道，只有 1/3 松键位移不超过 2.5 cm。10° 不加辅助 0/3；整段固定 valley 或提前切 crest 也各 0/3。 |
| 新版松键动作（不改权重） | [原 3 条件](release-paired.json) + [另外 4 条件](release-additional.json)：5° 整坡加停稳 2/7 → 7/7；平地前进加停稳 4/7 → 7/7 | 鸭子收到松键立即停止走步，以 0.45 秒过渡回站姿。整坡 7 项松键位移均小于 2.5 cm，不代表任意地面 100%。 |
| 48 项短程回归 | [使用新停稳方式 15/48](teleop-soft-stop.json)，此前 10/48，原已过项无新增失败 | 仍未通过持续转向、复合键和 10°；不能升格为实机可用。 |
| 真实硬件 | 未验收 | 未连接本组的实体鸭；不能用虚拟传感器或参考录像作实机成绩。 |

[下载两条完整 1 倍速录像（5°/10°）](v103-keyboard-ridge-1x.mp4?raw=true)。同一初始横滚 0°、摩擦倍率 1.0，使用新版松键过渡；脚本模拟持续按 W，而非人工摇杆实录。模拟键盘到板端控制循环；未走网络。显示仿真时间、按键和实测位置。10° 片段到保护触发为止，无跳段。

## 2. 组员：先在电脑复现

用一个新目录克隆，不覆盖你们已有的仓库。依赖版本见仓库中的测试清单。在 Windows 电脑运行（不是树莓派或 Orange Pi 的安装命令）：

```powershell
git clone --single-branch -b method/pc-wifi-v103 https://github.com/3535348582-prog/miniduck-simulation.git miniduck-v103
cd miniduck-v103
python -m pip install -r methods/pc-wifi-teleop-v5/kit/sim_bench/requirements-tested.txt
python methods/pc-wifi-v103/board.py --check
python methods/pc-wifi-v103/test_contract.py
python methods/pc-wifi-v103/evaluate.py --soft-stop --out teleop-local.json
python methods/pc-wifi-v103/evaluate_release.py --out release-original-local.json
python methods/pc-wifi-v103/evaluate_release.py --additional --out release-other-local.json
python methods/pc-wifi-v103/evaluate_ridge.py --out ridge-local.json
python methods/pc-wifi-v103/keyboard_sim.py --grade 5
```

仿真窗看鸭子，**焦点放在按键小窗**；按一下空格解锁，等一秒，再按住方向键。W/S 前进/倒退；A/D 原地左转/右转；WA/WD 边走边转；Q/E 横移；Shift+W/S 面对坡面向前上/下坡（Shift+S 不是倒车）；松键归零；Esc 退出。Tab 只代表操作者确认平地终点后请求庆祝，不是识别终点的传感器。这是按键含义，不是通过能力列表。数字 1–6（松开方向键时选择）是正常/crest/valley/runout/plateau/crest_fast 手动提示，可在仿真和真实板端无动力预演中使用。GUI 默认使用新松键过渡；加 --legacy-stop 可复现实验对照。要重录相同对照，可安装 Pillow、imageio-ffmpeg 并执行 `python methods/pc-wifi-v103/record.py --out ridge-local.mp4`。

## 3. 组长：板端无动力联调

需预装项目板端运行环境。在鸭子架空、由现场人员确认电机无力、没有别的进程写舵机时，把**同一分支**克隆到板端 `~/miniduck-simulation`。保留该台机器自己的 IMU 标定、10 个关节偏置和左右脚开关映射；不要复制其他机器的标定。先在 PC 用正常 SSH 验证板端主机指纹、配好已有密钥（程序不会接收密码）。

```powershell
python methods/pc-wifi-v103/pc.py --keys
python methods/pc-wifi-v103/pc.py robot@ROBOT_IP --link-check
python methods/pc-wifi-v103/pc.py robot@ROBOT_IP --shadow --seconds 30
```

把 robot@ROBOT_IP 换成组长实际使用的用户名和地址；若板端用虚拟环境，通过 `--python /绝对路径/bin/python` 指定。第一步核实按键表；第二步只回显电脑按键、有效帧数和最大收包间隔，不碰 GPIO；第三步读取真实 IMU、脚底、关节，用真实模型计算**拟发送**目标，输出 `SHADOW` 行、实测关节和 `servo_position_writes=0`。此时动作历史是假想的，不是闭环实走。不能据此验证距离、足底打滑、坡前预判或 2 cm 定位。程序本身不负责把已上力的外部进程断电。`--live` / `--enable-motors` 明确拒绝。

## 4. 技术边界和下一项试验

步态原件为 `model/reference.npz`（e20d7bd9…），板端配对文件为 `model/policy.onnx`（22f4e227…）和 `model/policy.json`（d97a6b5f…）。75 维输入、10 个关节动作、50 Hz；启动时校验全部文件。V103 恢复策略还会根据地形、方向、支撑状态和不同摩擦的预判，决定何时调整步频、速度和航向。仅切到某个速度/步频，或仅更换 actor，不等价于移植这套恢复策略。

未开俯仰反馈的 10° 持续 W 的三次分别在 x≈0.21–0.22 m 触发姿态保护，上坡起点为 0.18 m；触发时未达到关节跟踪误差阈值。提前由测试标记发出 crest 提示虽前移几厘米，仍未成功。**下一项：对照到达坡顶后触发航向保护的四例与入坡仍失稳的六例，分开处理；不要通过放宽保护来提高分数。** 用相同按键、坡形、初态、摩擦对照，成功必须走出坡、正常松键停稳且不新增回退，然后再考虑现场逐级放行。只有 IMU + 脚底时，前方未知地形不能从仿真真值变成机载能力；电脑操作者可提供地形提示。真实路程采用地面标记/外部录像，不用 IMU 加速度双积分作验收。

核对已归档的真实地图快照时，另需原路线复现使用的课堂包和 native gate 资产（见[原路线复现说明](../../results/steel-will-20261204/)，不是物理机器人）。在仓库根目录运行：

```text
python methods/pc-wifi-v103/trace_parity.py --project . --classroom PATH_TO_MINIDUCK_CLASSROOM --assets PATH_TO_NATIVE_GATE --out snapshot-local.json
```

**坡段交接实验**：[原图 5 个实际恢复点、3 种方式、各最多 2 秒](native-handovers.json)。从同一运动中快照、同一动作历史和原图摩擦开始；普通 W 在 5 段中有 3 段提前触发航向姿态保护。给出当时正确档位（由原轨迹提供，不是自主识别），使用相对 IMU 航向，5 段都完成 100 个 tick，其中 619012 坡顶前进 10.8 cm。不含冷启动、实机或板端完整保护，不是整程成绩。用与 trace_parity.py 相同的参数运行 probe_handover.py 即可复核。
