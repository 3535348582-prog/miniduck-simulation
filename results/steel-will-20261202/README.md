# MiniDuck 钢铁意志十级空记忆评测

在同一张固定地图从起点出发，机器人拥有道路拓扑，出发时没有已发现墙、通行结果及陷坑耗时记录。本轮使用 MuJoCo 3.6 原生物理和冻结的 75 维观测、10 维动作步态策略。改变的是谷底支撑、坡顶交接、浅坑选路和多摩擦刹停，策略权重沿用已有资产。

## 最新整程结果

| 种子 | 结果 | 整程实测 |
| --- | --- | --- |
| 610107 | **通过** | **1051.60 秒**停稳，16/16 坡段、2/2 必经坑，无摔倒和碰撞。越线 5.55 mm，朝向误差 1.76°，停稳 3.04 秒后连续跳舞 10 秒，舞后稳站 2 秒。 |
| 610108 | **未通过** | 越过原先失稳的首段坡和浅坑附近。于 1095.62 秒在后段 9° 上坡摔倒，无碰撞。 |

成功种子在上轮同样从空记忆起步，1448.70 秒才停稳。本轮提前 **397.10 秒**，折返由 15 次减为 5 次。最新同配置测试 **1/2** 通过。测试中足底和地面摩擦系数设为标称的 0.92 倍，起步朝向偏置 −2.5°，终点线前移 0.10 m。整程时限为 1350 秒，稳定停车后必须在同一次仿真中完成庆祝。

## 录像与原始数据

- [在线播放完整 1 倍速录像](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#cold-complete) · [下载原始 MP4](../../docs/assets/steel-will-cold-complete-1x.mp4?raw=true)
- [最后 10° 上下坡、越线和庆祝原速片段](../../docs/assets/steel-will-cold-10deg-finish-1x.mp4?raw=true)
- [验收汇总](acceptance.json) · [成功场次的报告与完整关节轨迹](cases/610107/) · [失败场次的报告与完整关节轨迹](cases/610108/) · [SHA-256 校验清单](manifest.json)
- [谷底三档摩擦回放](cold_valley_3friction_replay.json) · [浅坑出口短段回放](cold_a6_pit_exit_probe.json) · [9° 上坡落脚诊断](cold_b8_crest_forecast_probe.json)

录像由已保存的原生姿态轨迹逐帧渲染。短段诊断从失败前的状态重放，结果限于对应坡段。整程汇总中的早期方案属于开发对照，通过率以本节最新的两个同配置场次计算。真机与陌生地图仍待独立验收。

## 复跑

使用 Python 3.13 和仓库的 [依赖版本](../../requirements.txt)。小组成员可解压 [课堂运行包](https://github.com/Nautilus-Grx/Duck/blob/3535348582-prog/miniduck-from-scratch/portfolio/miniduck-from-scratch/packages/miniduck-source-runtime.zip?raw=true)，并将两个路径参数指向包内的课堂环境和原生评测资源。复跑入口会校验冻结 actor 的 SHA-256。

```bash
python -m pip install -r requirements.txt
python work/steel_will_cold_start_20261202/reproduce.py \
  --classroom /absolute/path/to/miniducktraining_classroom \
  --assets /absolute/path/to/work/miniduck_native_gate_20261123 \
  --seed 610107 --out runs/cold-610107
python work/steel_will_cold_start_20261202/reproduce.py \
  --classroom /absolute/path/to/miniducktraining_classroom \
  --assets /absolute/path/to/work/miniduck_native_gate_20261123 \
  --seed 610108 --out runs/cold-610108
```

每次使用新的输出目录。结果在 `result.json`，完整姿态和逐帧路径在 `precision/trace.npz`，落脚预测、状态切换和失败原因在 `precision/report.json`。可加 `--smoke` 先运行 235 个仿真秒检查环境接入。

使用小组运行包解压后的环境，从起点复跑前 235 秒。位置、姿态、步态指令和相位与通过场次的对应记录逐行一致。[复跑检查](reproduction-smoke.json)

- [复跑入口](../../work/steel_will_cold_start_20261202/reproduce.py)
- [谷底、坡顶和刹停入口](../../work/steel_will_cold_start_20261202/run_ascent_handover.py)
- [浅坑路线选择](../../work/steel_will_cold_start_20261202/tools/run_observed_route_cost.py)
- [空记忆](cold-memory.json) · [摩擦配置](friction-092.json)
