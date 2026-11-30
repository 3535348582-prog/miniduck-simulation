# MiniDuck 十级综合场 · 2026-11-30

这轮使用本地 CPU 和 MuJoCo 3.6，在同一张 B 路封闭的钢铁意志十级地图上，对照测试临时封路、急弯配速、波浪坡支撑和终点庆祝。PPO 冻结策略 SHA-256 为 `e20d7bd9a8bd9138dfe5e51e6c8d0e60b44d4dd08c57fa6a8e4e773dce058eb7`。本轮改动在导航和控制层。

| 验收 | 结果 |
| --- | --- |
| 急弯限速，同起点 `146308` | 终点停稳用时 **1003.94 → 948.94 秒**，16 个必经坡段和 2 个必经坑均通过。零跌倒、零碰撞。 |
| 封路后就近换路 | 4 个配对种子都减少了回到起点附近的绕行。合并提速后有整图侧翻，作为候选保留。 |
| 首段波浪坡 | 原版 5/7。波谷与坡脚增加侧向支撑评分后 **7/7**，两次救回，五次原通过均保住。共完成 47 次短段对照、13 次整图执行。 |
| 波浪坡整图候选 `149053` | 原版 232.90 秒在波谷跌倒。候选 **954.14 秒到终点停稳**，误差 4.43 cm，随后连续 10 秒庆祝、舞后稳停 2 秒。候选在其他起点仍有整图回退。 |
| 2 cm 庆祝门槛 | 点模式要求机身定位点在 2 cm 半径内。线模式要求确认越过终点线并留在越线后 0–2 cm。检验计入位置误差与连续 3 秒停稳。短段精确仿真在线后 1.25 cm 处触发庆祝；终点前的实体挡板试验触发提前停车、零碰撞、零庆祝。 |

两条完整演示通过的是记忆辅助导航和庆祝验收，当轮重新确认 14 面墙中的 2 面。两条旧整图终点误差是 3.53 cm 和 4.43 cm，按新的 2 cm 点模式不会触发庆祝。真实场地的定位、路障感知与终点标记仍需真机验收。

## 录像与数据

- [在线播放急弯配速完整实录，16:01](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#speed-full) · [下载原片](../../docs/assets/steel-will-speed-complete-1x.mp4?raw=true)
- [在线播放波浪坡候选完整实录，16:06](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#wave-full) · [下载原片](../../docs/assets/steel-will-wave-complete-1x.mp4?raw=true)
- [在线播放波谷对比，35 秒](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#wave-comparison) · [在线播放过线及胜利舞，20 秒](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#victory-dance)
- [42 条导航配对](merge-paired-300.json) · [就近换路](local-route-choice.json) · [55 秒整图对照](speed-full-course-146308.json)
- [波浪坡逐起点配对](wave-paired-290.json) · [整图评测](wave-full-course.json) · [全程舞蹈及连续状态](wave-finish-149053.json)
- [点、线及终点挡板短段验证](precision-finish-probe.json) · [短段验证脚本](../../work/miniduck_fixed_maze/steel_will_finish_probe.py)
- [再次运行的结果、输入和轨迹校验](native-reproduction.json)
- [录像 SHA-256 和源码文件](manifest.json)

## 源码与复跑

使用本仓库源码、冻结步态策略和同一道路记忆，在本地 CPU 重新运行了两个整图种子。146308 在 942.42 秒过线、948.94 秒停稳，149053 在 947.82 秒过线、954.14 秒停稳。两次均完成 16 个必经坡段、2 个必经坑、10 秒舞蹈与舞后 2 秒稳停，零跌倒、零碰撞。新生成的两个 `trace.npz` 分别与归档的 SHA-256 一致。2 cm 短段复验的四个结果也与归档一致。

- [波浪坡对照入口](../../work/miniduck_fixed_maze/steel_will_valley_support_trial.py)
- [导航、终点停车与庆祝门](../../work/miniduck_fixed_maze/steel_will_curriculum.py)
- [点与线的 2 cm 判定](../../work/miniduck_fixed_maze/steel_will_precision_finish.py)
- [冻结地图、旧道路记忆和配速控制器](fixtures/)

复跑所需的匹配课堂场景和冻结策略见[项目环境说明](../../README.md#完整迷宫复跑)。在仓库根目录使用 Python 3.13 和 MuJoCo 3.6。以下命令依次复跑急弯配速整图（146308）、波浪坡候选整图（149053）与 2 cm 终点短段。每次复跑使用新的输出目录。

小组成员可从小组分支下载[课堂运行包](https://github.com/Nautilus-Grx/Duck/blob/3535348582-prog/miniduck-from-scratch/portfolio/miniduck-from-scratch/packages/miniduck-source-runtime.zip?raw=true)。解压后，`MINIDUCK_TRAINING` 指向包中的 `miniducktraining_classroom`，`MINIDUCK_ROOT` 指向包中的 `work/miniduck_native_gate_20261123`。这套包的场景与冻结权重已通过原生加载测试。

```bash
export MINIDUCK_ROOT=/absolute/path/to/runtime-assets
export MINIDUCK_TRAINING=/absolute/path/to/miniducktraining_classroom
export PYTHONPATH="$PWD/work/miniduck_native_gate_20261123:$MINIDUCK_TRAINING/training:$MINIDUCK_TRAINING/vendor"
previous="$PWD/results/steel-will-20261130/fixtures/level_10_codex_merge_20261130"
python work/miniduck_fixed_maze/steel_will_valley_support_trial.py reference 146308 \
  --classroom "$MINIDUCK_TRAINING" --previous "$previous" --out runs/steel-will-reproduction \
  --seconds 2720 --full-course --live-finish
python work/miniduck_fixed_maze/steel_will_valley_support_trial.py capture_transitions 149053 \
  --classroom "$MINIDUCK_TRAINING" --previous "$previous" --out runs/steel-will-reproduction \
  --seconds 2720 --full-course --live-finish
python work/miniduck_fixed_maze/steel_will_finish_probe.py \
  --classroom "$MINIDUCK_TRAINING" --out runs/steel-will-reproduction/precision-finish-probe.json
```

两个整图命令分别在 `reference_2720/146308/` 和 `capture_transitions_2720/149053/` 下保存结果。种子目录中的 `outcome.json` 记录验收与输入哈希，下一层的 `report.json` 和 `trace.npz` 保存逐项验收及新生成的轨迹。

此处的冻结复跑保留原版终点规则。要验证 2 cm 庆祝门，在布局的 `celebration_finish` 中配置 `mode` 和实测 `position_bound_m`。点模式使用 `xy`，线模式使用 `start_xy`、`end_xy` 和 `approach_direction`。未知位置误差时，庆祝门保持关闭。该门负责决定何时允许起舞。
