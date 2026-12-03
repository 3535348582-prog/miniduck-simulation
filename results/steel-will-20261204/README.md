# 钢铁意志整图支撑控制 · 2026-12-04

本轮在 MuJoCo 3.6 中复验波浪坡、坡顶交接、下坡落脚和终点庆祝。冻结的 75 维观测、10 维动作步态策略用于所有场次。控制器用仿真中的接触、姿态、速度和前方地面采样判断是否延续支撑。验收范围为固定仿真地图，实机和陌生地图仍待验证。

## 结果

| 数据 | 完整整图结果 |
| --- | --- |
| V94 开发复验 613603 | 1251.84 秒，首段上坡支撑修正后通过 |
| V94 开发复验 613604 | 1256.98 秒，第二次爬升支撑修正后通过 |
| V94 开发复验 613607 | 1235.42 秒，A3 谷底前调整步频后通过 |
| V94 第十七批独立验收 | 2/7，5 场跌倒。100 场中至少 99 场通过的门槛已不可达，停止继续派发 |

三个开发场次均有 16/16 坡段、2/2 必经坑的物理接触证据。613607 在 407.22 秒实测启用谷底支撑，步频切换到 1.12 倍。终点入线 3.64 mm，停稳 3.04 秒，庆祝 10 秒，舞后保持 2 秒。独立失败仍出现在 A1、A3 和 B8 的坡段交接，开发复验未计入独立通过率。

## 后续开发候选 V100

V94 独立验收的五条跌倒反例在各自修正版中均完成开发整图复跑。613702 使用 V98，613703 使用 V97，613704 使用 V96，613705 使用 V100，613706 使用 V99。[逐次结果](acceptance.json)

613705 在 V94 的 B8 下坡于 1102.82 秒失稳。V100 的同一初始条件复跑在 1244.36 秒停稳，16/16 坡段、2/2 必经坑通过，全程无跌倒、碰撞，越线 5.01 mm，停稳 3.04 秒并完成庆祝与舞后保持。该轨迹在 A1 触发了圆顶支撑，在 A9 触发了陡坡单足支撑。这条轨迹未触发 V100 新增的双足下坡保护，因此只确认整个候选完成此次整图。

[V100 控制器](../../work/steel_will_support_20261204/controllers/run_wave_v100_descent_support_load.py) · [配置](../../work/steel_will_support_20261204/recipe-v100.json) · [整图原生数据](cases/613705/) · [B8、10° 坡和庆祝原速片段](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#support-runout)

复跑 V100 时，在下方命令中加入 `--recipe work/steel_will_support_20261204/recipe-v100.json`，将 `--seed` 改为 `613705`。V100 将在独立种子上另行验收。

## 原速视频与复现

- [在线播放种子 613607 的完整原速录像](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#support-complete) · [下载 MP4](../../docs/assets/steel-will-support-v94-613607-1x.mp4?raw=true)
- [独立验收及开发结果](acceptance.json) · [代表场次原生数据](cases/613607/) · [校验清单](manifest.json)
- [V94 控制器](../../work/steel_will_support_20261204/controllers/run_wave_v94_valley_forward_momentum.py) · [冻结配置](../../work/steel_will_support_20261204/recipe.json)

运行条件与[上轮空记忆评测](../steel-will-20261202/)一致。安装仓库依赖，使用小组公开说明中对应的课堂环境与运行包。复跑入口校验冻结模型哈希。

```bash
python -m pip install -r requirements.txt
python work/steel_will_support_20261204/reproduce_support.py \
  --classroom /absolute/path/to/miniducktraining_classroom \
  --assets /absolute/path/to/miniduck_native_gate_20261123 \
  --seed 613607 --out runs/support-613607
```

每次使用新的输出路径。可加 `--horizon 235` 先检查起点和 A1。正式整图时限为 1350 秒，结果和原生姿态见输出目录的 `result.json` 与 `precision`。代表录像直接由这条整图物理轨迹生成。

用仓库内的复跑入口重新执行种子 613607 的前 235 秒。位置、关节姿态、步态相位和控制指令与整图对应部分逐条一致。[复现检查](reproduction-smoke.json)
