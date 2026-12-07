# V103 组件交接（只做仿真复现与接训）
[下载对应组件 ZIP](downloads/v103-components.zip?raw=true)。已有完整分支的组员不用重新下载。

| 要找的部分 | 文件 / 作用 |
|---|---|
| 底层步态 | [reference.npz](model/reference.npz)、[policy.onnx](model/policy.onnx)、[policy.json](model/policy.json)：原有 actor 和部署契约，不是新训练的 V103 权重。 |
| 接续训练 | [原生 122880 步检查点及入口](training/)：actor、critic 和归一化；不含精确续跑的优化器/RNG 状态。 |
| V103 新增内容 | [任务层源码与配方](../../work/steel_will_support_20261204/)：保留 V94、V100–V103 的依赖链；控制选路、变速及恢复，不替代步态网络。 |
| 原始证据 | [整图验收和逐种子记录](../../results/steel-will-20261204-three-recovery/)：619002/619012/619013 是已知开发种子，619011 是单独的回归对照。 |

解压到空目录，保留目录层级。在已装依赖的训练环境中，从解压根目录运行：

    python methods/pc-wifi-v103/training/start.py --out runs/v103-preflight

这是无动力的参数一致性检查；不会训练、连接舵机或跑完整地图。训练环境及课堂包要求见 training/README.md。整图评测使用完整分支与相应仿真环境。ZIP 另附 SHA256SUMS.txt 以及原始整图验收说明。

原任务层包里的 weights_included=false 和本组件包附有配套权重不矛盾。任务层使用仿真状态与物理前向推演，不能把三个开发种子通过解读为实机已通过，或将任务层直接替换 Orange Pi 的舵机控制器。
