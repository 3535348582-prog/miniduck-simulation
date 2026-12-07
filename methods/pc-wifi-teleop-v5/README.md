# 原 V5 遥控入口已迁移至 V103

远端 V5 分支已删除。这个旧名字只是 V103 复用的通信/仿真目录，不是训练分支或步态来源。组员请切到 `method/pc-wifi-v103`，按[原生训练入口](../pc-wifi-v103/training/)起步。不要继续使用以前解压的 V5 包。

1. [下载 V103 离线代码和模型包](../pc-wifi-v103/downloads/miniduck-pc-wifi-v103.zip?raw=true)。旧 ZIP 下载链接现在也提供同样字节。Python 依赖另装，不含其他步态权重。
2. [按组员说明运行 V103](../pc-wifi-v103/README.md)：先校验模型，电脑仿真，再做 Wi-Fi 无动力联调。
3. 旧命令入口 `kit/pc_control.py` 也转到 V103。旧参数 `--model v35` 不再接受；`--live` 仍锁定。10° 仿真个案通过，不等于真机可上坡。

同仓库保留的旧实验结果不作为本分支的能力证明。确需回溯可读[旧 V5 方法快照](https://github.com/3535348582-prog/miniduck-simulation/tree/d5759a3/methods/pc-wifi-teleop-v5)。
