# 无头 MiniDuck 香橙派部署

## 1. 适用范围与流程

适用于 Orange Pi Zero 2 W、BNO055、10 个 STS3215 舵机、两个脚底开关的无头 MiniDuck。此文档不适用于直接运行有头 14 关节策略。

顺序：安装系统 → 连接网络 → 安装运行时 → 检查接线 → 舵机 ID/零位与 IMU 标定 → 只读检查 → 仿真验收 → 安装学生自己的策略 → 缓慢归位 → 有人保护的短时键盘测试。

环境安装和文件复制不会驱动舵机。`turnon.py` 会驱动舵机；`walk_keyboard.py --enable-motors` 会进入真实控制；这两条命令必须由现场操作者主动执行。

## 2. 给香橙派安装系统

1. 从 Orange Pi 官方对应 Zero 2 W 的下载页面获取 64 位 Linux 镜像，不要给它刷树莓派专用镜像。
2. 用镜像写入工具写入 TF 卡，校验写入结果后安全弹出。
3. 首次通过显示器/串口或镜像说明提供的方式登录，创建自己的用户并立即修改默认密码。
4. 配置 Wi-Fi，机器人和自己的电脑连接同一个网络，确认 SSH 服务已开启。

在香橙派终端：

```bash
uname -m
cat /proc/device-tree/model
hostname -I
whoami
```

架构应是 `aarch64`，板卡应对应 Zero 2 W。示例用户名 `orangepi`，主机名可以不同，不要仅凭主机名判断是树莓派。

在自己的电脑终端：

```bash
ssh orangepi@192.168.1.101
```

IP 为示例，按自己的网络替换。不要把老师的密码放进公共仓库，也不要把 SSH 登录密码写进 Python 脚本。

## 3. 安装独立运行环境

香橙派不需要 CUDA、JAX、Brax、Isaac Gym 或训练模型的 critic。只复制运行时，减少卡上空间占用。

在训练服务器上：

```bash
cd ~/miniducktraining_classroom
scp -r deployment orangepi@192.168.1.101:~/miniduck_runtime
scp environment/robot.txt orangepi@192.168.1.101:~/miniduck_runtime/requirements.txt
```

香橙派安装系统依赖：

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-dev build-essential \
  libgpiod-dev gpiod i2c-tools libudev-dev pkg-config
```

运行时依赖文件以 Python 3.11 为目标。若当前系统不是该版本，可安装对应 Miniforge aarch64 并创建独立 Python 3.11 环境，不要把 x86_64 的服务器环境复制到 ARM 板上。系统 Python 3.11 时：

```bash
python3 -m venv ~/.venvs/miniduck-runtime
source ~/.venvs/miniduck-runtime/bin/activate
python -m pip install --upgrade pip
cd ~/miniduck_runtime
python -m pip install -r requirements.txt
python -m pip check
python hardware_setup.py api
```

`api` 只检查 `rustypot.feetech` 是否存在，不打开串口。锁定 rustypot 0.1.0 是因为此运行时使用该版本的接口，不要直接安装最新主版本替代。[原运行时依赖定义](https://github.com/apirrone/Open_Duck_Mini_Runtime/blob/v2/setup.cfg)

课堂入口使用当前激活的 Python，不会隐式跳转到老师旧的 `duck313` 环境。在 `python --version`、`which python` 中确认解释器；不要混装训练环境与 ARM 运行环境。

## 4. 接线与设备权限

所有引脚按 **40 针排针的物理编号**，不是 BCM 编号，也不是 GPIO 行号。看清板子 pin 1 标记，对照 [官方排针图](http://www.orangepi.org/img/zero2W/0825-zero2w-img21.png)，断电接线。

| 功能 | 物理引脚 | 说明 |
|---|---:|---|
| IMU 3.3V | 1 | 仅连接支持该供电的 BNO055 模块 |
| IMU SDA | 3 | I2C1 |
| IMU SCL | 5 | I2C1 |
| IMU GND | 9 | 共地 |
| 左脚开关信号 | 15 | PI5，GPIO 行偏移 261 |
| 左脚开关 GND | 14 | 与信号构成常开开关回路 |
| 右脚开关信号 | 13 | PH3，GPIO 行偏移 227 |
| 右脚开关 GND | 20 | 与信号构成常开开关回路 |
| 主控稳压 5V | 2 | 仅在板卡/扩展板设计允许的供电方式下使用 |
| 主控电源 GND | 6 | 共地 |

这是 10 个不同物理位置，避免两个器件都抢占同一个接地针。GND 可按固定扩展板线路选用其他共地针，不能把信号针当作 GND。

**不要把舵机电池原始电压接入 5V 或 3.3V 排针。** 主控用合规稳压供电，舵机走其专用电源路径；避免主控 USB 与外部 5V 错误反灌。具体电源拓扑以扩展板设计为准。首次接线请老师核对，断开充电器后再做动作测试。

在系统板卡配置工具中启用物理 3/5 对应的 I2C1，然后重启。不同官方镜像的菜单和 overlay 名可能不同，不要照抄树莓派的 `raspi-config`。本运行时通过设备树的 `5002400.i2c` 识别 I2C1，不假设总叫 `/dev/i2c-1`。

```bash
ls -l /dev/i2c-* /dev/gpiochip* /dev/ttyACM*
i2cdetect -l
gpiodetect
```

将用户加入设备所属的组。先用 `ls -l` 确认系统实际组名，常见为 `dialout`、`i2c`、`gpio`；不存在的组不能机械照抄。加入后需要注销重登录。不要用长期 `chmod 777 /dev/...` 代替正确权限。

## 5. 舵机编号与机械装配

使用厂家工具逐个配置舵机 ID、通信波特率和位置模式，避免多个相同 ID 同时挂总线。主控串口默认 `/dev/ttyACM0`，波特率 1,000,000。

| 关节 | 左侧 ID | 右侧 ID |
|---|---:|---:|
| 髋旋转 yaw | 20 | 10 |
| 髋侧摆 roll | 21 | 11 |
| 髋前后 pitch | 22 | 12 |
| 膝 | 23 | 13 |
| 踝 | 24 | 14 |

左右按机器人自己的左右算。不要因为面对机器人看到左右相反，就在代码里交换左右关节。

软件 home 是：左右髋 yaw/roll 为 0；左髋 pitch 为 -0.399379879236，右髋 pitch 为 +0.399379879236；两膝 1.5；两踝 -0.623843669891，全部为 rad。不是让膝盖所有实体结构都以肉眼 1.5 rad 放置，机械角必须按模型关节定义与装配基准对应。

在电脑上用 `python miniduck.py view --model-only` 检查站姿，结合自己的装配基准测量和校准。身体倾角由整条关节链和足底姿态共同决定，不是向 `duck_config` 写一个身体 pitch 值。

![无头 MiniDuck 的仿真结构与站姿示意](assets/model_pose.png)

上图仅作结构和站姿示意，不能仅凭透视照片反推出精确关节零位。外壳、脚掌颜色不是策略输入。

## 6. 建立自己的关节 offset

关系为：`舵机目标 = 模型逻辑角 + joints_offsets`。读回时会减去 offset，并选择靠近 home 的 2π 分支。不能再随意额外加 2π、乘单腿动作倍率或加入 yaw trim。

一种明确的标定方式：舵机处于可手动摆放状态，使用夹具或测量将每个关节放在独立已知的逻辑角，记录这十个角。**不能把机器人随便放着就当作已知 home。** 最好先单关节验证方向和零点，再装配闭环。

新建 `known_pose.json`，写入测量/夹具确定的十个逻辑角；已确认处于模型 home 时才可使用 `deployment/examples/home_pose.json`。扶稳并确保所有舵机没有主动程序占用后：

```bash
python hardware_setup.py capture-offsets \
  --known-logical-pose known_pose.json --pose-physically-verified \
  --output ~/duck_config.candidate.json
```

该工具只读位置并写候选 JSON，不发目标、不改舵机 EEPROM、不自动断力矩。核对十个关节、符号与 IMU 实际安装方向后，将候选配置作为自己的 `~/duck_config.json`。工具默认 `imu_upside_down=false`；若实际采用倒装 IMU，捕获时加 `--upside-down`，后续标定使用相同约定。

已有自己的配置时先备份，不自动覆盖。不要使用老师的 offset，也不要用一次承重位置误差反推 offset；负载、齿隙和控制延迟不是机械零位。

## 7. IMU 标定

舵机不运行、有人稳固支撑机身，按 BNO055 的标定要求改变传感器朝向，再放稳静置；加速度计需要不同静止朝向，gyro 需要静止，磁力计需要相应空间运动。不要只在一个朝向等待所有分量满级。详见 [Adafruit 标定说明](https://learn.adafruit.com/adafruit-bno055-absolute-orientation-sensor/device-calibration)。正装示例：

```bash
python hardware_setup.py calibrate-imu
```

倒装传感器时：

```bash
python hardware_setup.py calibrate-imu --upside-down
```

校准值保存到 `~/.config/miniduck/imu_calib_data.pkl`。不要用学生之间复制 pickle 的方式代替标定；只加载自己产生或可信来源的数据文件。标定完成会退出，不会行走。

部署时读取的 `imu_upside_down` 必须与校准时的实际安装一致。正常朝上、静止时重力模长应接近 9.81，按合同方向 Z 为正；前后倾主要反映 pitch，左右倾主要反映 roll。不能为通过姿态保护而把错误符号硬改成绝对值。

## 8. 脚底开关检查

只给主控/传感器上电，不启动舵机程序：

```bash
python hardware_setup.py contacts --seconds 20
```

显示顺序 `[左,右]`：

- 两脚离地且开关未受压：`[False, False]`。
- 只按左脚：`[True, False]`。
- 只按右脚：`[False, True]`。
- 双脚真实着地且都被压下：`[True, True]`。

不能把断开的开关在代码里恒设为 True。悬空但开关碰支架，也不算有效触地检测。

## 9. 安装学生训练并验收过的策略

从训练服务器复制两个同名文件：

```bash
scp student_models/miniduck_policy.onnx orangepi@192.168.1.101:~/
scp student_models/miniduck_policy.json orangepi@192.168.1.101:~/
```

在香橙派执行：

```bash
source ~/.venvs/miniduck-runtime/bin/activate
cd ~/miniduck_runtime
python install_student_policy.py ~/miniduck_policy.onnx
python walk_keyboard.py --check
```

安装器先检查模型合同、SHA 和输入输出，已有策略会备份，不会驱动机器人。`--check` 不打开 IMU/GPIO/串口，只测模型推理时间。看平均值也看长尾，不能每帧接近 20 ms 才勉强运行。

输入必须是 `[1,75]`，输出 `[1,10]`。64/67/73/101 维旧策略、有头策略及其 JSON 不能混用。

## 10. 首次归位

平整地面、双腿及线缆无遮挡、有人全程防摔、物理急停可用、充电器断开。确认没有其他程序同时控制串口。

```bash
python turnon.py --transition_duration 6 --max_pose_error 0.10
```

这是动作命令，会用低增益起始后缓慢进入模型 home，最终使用归位 P=30、D=0。正常结束保持力矩；异常尝试断力矩。打印十个关节的 measured/init/error，必须逐项检查，不是只看最后一个 READY。

独立站稳后再继续。不稳定时先扶住并停止排查，不通过扩大 `max_pose_error` 让检查虚假通过。offset、左右顺序和机械装配需要先对齐。

## 11. 由学生自己键盘控制

在有真实终端的 SSH 会话中，不要后台启动，不要重定向标准输入：

```bash
python walk_keyboard.py --enable-motors --max-seconds 60 \
  --forward-speed 0.04 --backward-speed 0.04 \
  --lateral-speed 0.06 --yaw-speed 0.25
```

默认暂停。点击终端、按空格/P 解暂停，先保持 home 1 秒，再按住方向键。

| 按键 | 作用 |
|---|---|
| W/S | 前进/后退 |
| A/D | 左移/右移 |
| Q/E | 左转/右转 |
| 空格/P | 暂停/恢复 |
| 0 | 清除方向，回 home 保持 |
| Esc/Ctrl-C | 退出并尝试断力矩 |

方向依赖终端按键自动重复，松开后最多约 0.65 秒停止续指令。没有方向指令时不调用行走策略、不推进步态相位，而是按目标速度限制回 home 保持。停步回位仍可能有一次有限调整。

60 秒结束、退出或保护触发都会尝试断力矩，机器人随即失去主动支撑，必须接住。不要把“断力矩后倒下”混同为策略行走中摔倒，也不要因此删除所有保护。

先 W 测 1 秒，再测 3 秒；确认站立和停步切换都可控，再逐方向测试。每个方向单独录日志，不要一开始连续一分钟混合动作。最后才做重复测试。

最终训练上限为 X=0.08、Y=0.10、yaw=0.45。首次真机不要用上限。软件保留倾斜、跟踪误差、时序、传感器新鲜度和平移 15° 航向保护；不把放宽这些保护作为正式部署优化办法。

## 12. 日志与排查

日志默认在 `~/miniduck_runtime/logs/keyboard_*.jsonl`，记录模型/配置/IMU 标定 SHA、命令、观测、动作、发送目标、读回关节、接触、pitch/roll 和退出原因。

测试者记下：动作方向、是否扶/拉/搬动、是否真的摔倒、是否是程序结束断力矩。人工干预后的位移不用于评价自主轨迹；结束后接住和运动中持续托住不是同一件事。

不要只发一句“模型不好”。需要日志、相同命令下的仿真录像、实测零位/传感器检查结果。左右脚不一致时优先比较同关节的发送目标与读回，而不是肉眼猜舵机坏了。

完整排查顺序见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)。完成全部验收前，不设置开机自动行走，不在桌面或无人保护时测试。
