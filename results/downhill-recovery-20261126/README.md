# MiniDuck 坡顶与下坡恢复实验

2026 年 11 月 26 日，MuJoCo 3.6 原生仿真。实验从 V8 的连续物理轨迹恢复状态，在相同起点比较保留原动作和短时修正动作。目标是让鸭子在下坡明显失稳之前做出修正。

## 冻结基线

固定 10° 单坡独立验收为 **100/100**。包含六段 5°–10° 坡、迷宫选路和终点庆祝的 V8 扩大验收，计划 100 次，目前 **68 次有可核验完整报告，11 次严格通过，57 次失败**。其余 32 次缺少匹配的完整记录。逐种子表同时记录已通过的坡段、终点和舞后停稳。[V8 扩大验收](v8-maze-verified.json) · [固定单坡与迷宫代表试验](../evaluation-summary.json)

## 第一轮动作选择器

从一个开发状态 `106104` 采集三种动作各两次回放。用同一组状态特征做 50 次梯度更新，使训练目标从 1.1523 升到 1.3575。六帧修正在该开发状态中跑完 9 秒，名义 V8 同起点回放 5.34 秒后跌倒。

| 独立种子 | 名义 V8 | 加载选择器 v2 |
| --- | --- | --- |
| `106107` | 9 秒无跌倒 | 9 秒无跌倒，零动作修正，记录状态与 V8 一致 |
| `106114` | 5.46 秒跌倒 | 5.44 秒跌倒，修正距跌倒约 0.2 秒 |

[权重与更新日志](selector-v2.json) · [开发回放](v2-development-replay.json) · [独立回放](v2-independent-replay.json) · [1 倍速对照录像](../../docs/assets/miniduck-recovery-v2-9s.mp4)

## 第二轮共享权重训练

这轮在本地 CPU 执行。将 `106114` 的决策状态前移到名义回放跌倒前约 1.6 秒。在这个固定开发状态，施加两种六帧修正均能跑完 9 秒。动作选择器只在运行时的风险条件触发后介入，平时沿用 V8。

使用 `106104` 和 `106114` 两个开发状态、8 次动作回放，共享一组权重并实际更新 100 次。训练目标由 1.1485 升到 1.3564。两条新种子按同一快照做名义 V8 与加载权重的配对回放。

| 独立种子 | 名义 V8 | 加载选择器 v3 |
| --- | --- | --- |
| `106102` | 3.90 秒跌倒，前进 0.5634 米 | 6.36 秒跌倒，前进 0.9834 米，施加一次六帧修正 |
| `106121` | 9 秒无跌倒，前进 1.2795 米 | 9 秒无跌倒，零动作修正，已记录的恢复指标与名义回放一致 |

独立危险种子多走了 **0.4200 米**，跌倒推迟 **2.46 秒**。V8 继续作为冻结基线。下一轮需要从更多独立轨迹学习失稳前兆，并对触发时刻做配对比较。之后用完整迷宫检查六段坡、出口和庆祝。

[共享权重与更新日志](selector-v3.json) · [逐种子回放判定](v3-independent-replay.json) · [独立验证对照录像](../../docs/assets/miniduck-recovery-v3-9s.mp4)

## 直接训练与触发条件对照

后续窗口由 Codex 直接执行本地 CPU 训练和原生物理回放。静态风险分类器更新 1,500 次，加入姿态变化率后的分类器更新 2,000 次。动作收益模型使用 9 组配对回放，拟合六帧修正相对于 V8 的收益。三个控制候选共完成 12 次开发回放，随后完成一个新种子的两次独立配对回放。

| 开发种子 | 名义 V8 | 放宽触发条件 | 学习风险触发 | 学习动作收益 |
| --- | --- | --- | --- | --- |
| `106100` | 9 秒通过 | 9 秒通过 | 3.44 秒跌倒 | 5.94 秒跌倒 |
| `106104` | 5.34 秒跌倒 | 9 秒通过 | 1.04 秒跌倒 | 9 秒通过 |
| `106107` | 9 秒通过 | 2.02 秒跌倒 | 3.84 秒跌倒 | 9 秒通过 |
| `106114` | 5.46 秒跌倒 | 5.46 秒跌倒 | 9 秒通过 | 9 秒通过 |

动作收益模型在四个开发短段上通过 **3/4**，同时使原本能通过的 `106100` 跌倒。独立种子 `106103` 的 V8 与候选均完成 9 秒，前进距离分别为 1.0893 米和 1.0869 米。预选的 `106123` 在坡顶快照采集前结束，补测 `106124` 在 76.72 秒跌倒，同样未到采集区域。独立短段验证实际覆盖一个新种子。

13 组已保存的名义与候选配对中，介入前的恢复指标最大差异均为 0。当前候选仍有正常样本回归，正式部署继续使用冻结 V8。下一轮需补充支撑脚接触、步态相位和关节状态，再采集同状态下有益与有害动作的对照。

[完整逐次结果](direct-training-window.json) · [动作收益模型](benefit-model.json) · [静态风险训练](risk-gate-static.json) · [时间序列风险训练](risk-gate-temporal.json) · [开发对照录像](../../docs/assets/miniduck-benefit-development-9s.mp4)

## 复现权重更新

动作选择器以 V8 预演风险、机身倾角、角速度和偏置为输入，在保留原动作与短时修正之间选择。每个状态的训练目标是各动作回放收益在当前概率下的期望值。回放收益计入存活时间、前进距离和动作成本。从仓库根目录运行下列命令可用公开输入重新计算权重和目标值。

```bash
python experiments/recovery_selector/replay_fit.py results/downhill-recovery-20261126/selector-v2.json
python experiments/recovery_selector/replay_fit.py results/downhill-recovery-20261126/selector-v3.json
python experiments/recovery_selector/replay_benefit_fit.py results/downhill-recovery-20261126/benefit-model.json
python experiments/recovery_selector/train_risk_gate.py --replay results/downhill-recovery-20261126/gate-training --out runs/reproduced-risk-gate.json
```

风险分类器和动作收益拟合使用 NumPy。公开训练数据可重现风险分类器权重和动作收益系数，匹配误差在双精度舍入范围内。风险模型文件中的保守阈值由健康开发轨迹计算，物理对照中的学习风险候选显式使用 `--risk-threshold 0.5`。动作收益模型使用其文件记录的阈值和相似度限制。

## 原生物理回放入口

使用项目主页说明的课堂依赖与已授权策略资产。先采集连续 V8 轨迹中的坡顶状态，再从同一快照分别运行名义模型和动作收益候选。

```bash
python work/miniduck_gate_20261126/capture_holdout.py --classroom path/to/classroom --runtime-assets path/to/runtime-assets --seed 106103 --out runs/106103.pkl
python work/miniduck_gate_20261126/replay_gate.py --classroom path/to/classroom --runtime-assets path/to/runtime-assets --snapshot runs/106103.pkl --out runs/nominal-106103 --label nominal --mode nominal --max-seconds 9
python work/miniduck_gate_20261126/replay_gate.py --classroom path/to/classroom --runtime-assets path/to/runtime-assets --snapshot runs/106103.pkl --out runs/benefit-106103 --label benefit --mode selector --selector-weights results/downhill-recovery-20261126/selector-v3.json --benefit-weights results/downhill-recovery-20261126/benefit-model.json --max-seconds 9
```

这些是坡顶起点的 9 秒短段试验。正式整程录像与仿真入口见[项目主页](../../README.md)。公开产物的校验值见 [manifest.json](manifest.json)。
