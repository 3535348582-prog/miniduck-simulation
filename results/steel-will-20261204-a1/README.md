# V100 波浪坡分段验收与步频试验

MuJoCo 3.6 原生仿真。控制器、地图、验收阈值和 75 维输入 / 10 维动作的步态权重均未改变。本轮测试的是地图起点到 A1 出口，以及从真实轨迹分叉的短窗步频调参，不能作为整图或真机验收。

## 进步点

- **A1 分段 6/6。** 种子 619001–619006 均从地图起点出发，在 235 秒窗口内完成 A1 两上、两下和出口。零跌倒、零碰撞。到 A1 出口为 206.66–215.30 秒，中位数 211.18 秒。[逐次验收](a1-acceptance.json)
- **找到下一档值得验证的步频。** 每个种子取谷底后两个真实状态，复原物理、动作历史和相位。每个状态在实测摩擦与其 90% 两档中分别试原步频、−5%、+5%、+10%，固定速度和航向指令，共 96 条 3.2 秒短回放。+5% 在双方都未失稳的 23 对试次中有 17 对前进更多，前进距离中位差 +4.37 mm。基线的 1 次失败在 +5% 未复现，且没有新增短窗失败。[原始数据](a1-cadence.json)
- **B8 同种子画面对比。** 在此前的完整开发轨迹中，种子 613705 的 V94 于 1102.82 秒跌倒，V100 通过整图并完成庆祝。新视频使用两条原生轨迹的同一时段，不调整播放速度。[原整图结果](../steel-will-20261204/acceptance.json)

## 缺憾点

+5% 仍有 6 对走得更少，且短回放不含全程恢复与调度。它只作为候选，不写入正式控制器，也不声称整图变快。下一项以同种子整图对照检查 A3 谷底和 B8 下坡，再决定是否只在稳定上坡状态使用步频加成。99/100 和实机尚未验收。

## 复跑与视频

[在线 A1 原速视频](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#v100-a1) · [在线 B8 同种子对比](https://3535348582-prog.github.io/miniduck-simulation/recordings.html#v100-b8-paired) · [SHA-256 清单](manifest.json)

需现有课堂环境与运行素材；路径和依赖参见[项目复现说明](../steel-will-20261204/)。从仓库根目录执行：

```bash
python work/steel_will_support_20261204/reproduce_support.py \
  --classroom /absolute/path/to/miniducktraining_classroom \
  --assets /absolute/path/to/miniduck_native_gate_20261123 \
  --seed 619001 --horizon 235 \
  --recipe work/steel_will_support_20261204/recipe-v100.json --out runs/trial_619001

python work/steel_will_support_20261204/sweep_a1_cadence.py \
  --classroom /absolute/path/to/miniducktraining_classroom \
  --assets /absolute/path/to/miniduck_native_gate_20261123 \
  --runs results/steel-will-20261204-a1/cases \
  --seeds 619001 619002 619003 619004 619005 619006 --out a1-cadence-rerun.json
```

从 `cases/trial_619001` 渲染 A1 片段时，使用原生渲染入口 `work/steel_will_cold_start_20261202/render_terminal_run.py`，设 `--start 159 --end 210`。统计与视频使用同一批原始物理记录。
