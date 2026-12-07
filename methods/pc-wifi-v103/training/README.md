# 队友接训：只从 V103 开始

**先分清两样东西：**V103 的整图表现来自步态网络 **和** 选路、变速、恢复控制代码。这里恢复的是 V103 实际使用的 122,880 步原生步态检查点（actor、critic、观测归一化）；同时校验 V103 路线配方和控制代码。不是把整图能力塞进一个新 actor，也不是证明真机已通过 10°。

### 1. 取得正确版本

    git clone --single-branch -b method/pc-wifi-v103 https://github.com/3535348582-prog/miniduck-simulation.git miniduck-v103
    cd miniduck-v103

原来只克隆 V5 的组员也可以在干净的旧仓库执行下面三行；有本地改动则保留原目录，用上面的新克隆：

    git remote set-branches --add origin method/pc-wifi-v103
    git fetch --prune origin
    git switch method/pc-wifi-v103

### 2. 验证起点（先跑这个，不训练）

在仓库根目录，用已有训练 Python 环境执行：

    python methods/pc-wifi-v103/training/start.py --out runs/v103-preflight

无需实体鸭、网络、GPU 或课堂包。验过的 CPU 环境：Python 3.13，JAX/jaxlib 0.9.2、Brax 0.14.2、TensorStore 0.1.86、ONNX Runtime 1.24.4、NumPy 2.4.0。输出必须是新目录。入口核对原生包、部署权重和路线指纹，再从原生张量构建 Brax actor 和 critic，不会用随机或旧权重兜底。

打开输出的 `start.json`：`parent=V103`、`exact_deployment_tensors=10`、`action_probe_rows=64`、`critic_finite_rows=64`、`act_max_abs_error ≤ 1e-5`。本次 CPU 实测最大动作绝对差约 **8.05e-7**，不是速度或过坡成功率。此步骤优化次数为 0。

### 3. 需要训练时才运行（独立候选）

在已装好原课堂依赖的 Linux 环境，提供老师原发的 `miniducktraining_classroom.tar.gz`，不要提供改过舵机出力的研究目录。该包不随本仓库再次发布。

    python methods/pc-wifi-v103/training/start.py --out runs/v103-probe-103 --train-probe /path/to/miniducktraining_classroom.tar.gz --seed 103

入口只接受 SHA-256 为 `3a720747b7a25bea3884fcda99bbe95568353b457fb51e6bb7cba4d83c2c8389` 的原课堂包，使用其中的物理环境、包装器和随机化。它不调用原课堂从零开始的 `tools/train.py`。先做上一步相同的权重对照，再将三组原生参数交给 Brax 的 `restore_params`，保留 critic，重新建优化器并指定新 seed。原包没有可精确恢复的优化器或环境随机状态，所以这是**以 V103 为起点的微调**，不是逐步重放旧训练。

这条命令预算为 1,280 条仿真转移，供验证接线，不是整图课程。只有写出新的 `candidates/` 检查点并确认 actor 改变才写 `candidate.json`；仅看到 `start.json` 不算训练成功。本次发布验证了参数恢复及前向一致性，未完成 Linux PPO 优化窗口。该程序不连接舵机。

### 4. 新候选怎么验收

用未修改的 V103 当对照，固定同一地图、场景种子和指令序列。分别记录整程到达、摔倒、碰撞、耗时。先复验平地和 5°，再复验 10° 过渡和下坡；键盘控制和自动选路分开报告。未做配对测试前不替换 V103，不把前向一致当作行走性能提升。课程若要求随机初始化的独立提交，不要将此微调写成从零训练。
