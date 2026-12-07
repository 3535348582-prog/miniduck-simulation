# 来源与许可

本教材在项目中保留第三方源文件中的版权和许可头。新增课堂入口与教学文档不能改变第三方许可。分发或公开修改时应保留本文件和 `licenses/`。

| 来源 | 锁定标识 | 用途 |
|---|---|---|
| apirrone/Open_Duck_Playground | b9be205ac64488c23504ca42e5ec790337adeec3 | 官方训练与模型参考 |
| apirrone/Open_Duck_Mini_Runtime | 376de65435c93486347cd601a31aa96951799896 | 官方运行时源码参考 |
| apirrone/Open_Duck_reference_motion_generator | 3d7bc6fd80e6c35587b2a5279314d946cf63456b | 程序化参考动作方法 |
| Brax | 0.14.2 的本地源码快照 | PPO、网络、checkpoint |
| MuJoCo Playground | 本地 0.2.0 源码快照 | MJX 包装与环境 API |

官方上游快照的逐文件哈希见 `training/sources.lock.json`。课堂包做了独立路径、从零课程和硬件入口适配，不应冒充官方未经修改的完整发行版。`vendor/` 中未使用的第三方机器人环境只是框架内容，不是其他课程训练任务。

参考数据是程序化动作和物理参数。课堂包不分发训练好的策略权重，不包含老师的机器人私有 offset、SSH 凭据或 IMU 标定文件。

运行需要从系统软件源或 Python 包源安装依赖，因此不是完全离线的操作系统镜像。
