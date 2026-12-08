# master-slave —— 7 轴 Nero 主从遥操 + Wuji 灵巧手

English guide: [README.en.md](README.en.md)

单臂(1 主 1 从)、同构关节映射、单机单进程。

```
主臂 Nero(零力拖动) ──CAN can_leader──┐
                                       ├─ teleop.py ──CAN can_follower──> 从臂 Nero
Wuji 手套 ──wuji_sdk───────────────────┘      └──USB──> Wuji 灵巧手(从臂法兰)

臂: 读主臂关节角 → 符号/零偏/软限位 → 慢速并拢(ALIGN) → 运动补偿跟随(FOLLOW), 100Hz
手: 手套 21 关键点 → wuji-retargeting → 20 DOF 关节角 → wujihandpy 实时控制器, 60Hz
```

臂和手是两条独立线程: 手套/手出问题不影响臂。

## 快速开始

```bash
conda activate wuji                 # 已含 pyAgxArm / wujihandpy / wuji_sdk
python tests/test_follow.py         # 离线逻辑测试
python teleop.py --mock --auto-start --duration 6    # 无硬件整链路自检

bash tools/can_up.sh --list         # 看两个 USB-CAN 的序列号, 核对 tools/can_up.sh 里的主/从对应
bash tools/can_up.sh                # 拉起 can_leader / can_follower @1Mbps (需要 sudo)
python tools/check_arms.py          # 只读体检: 固件版本 + 关节角, 不使能不运动

python teleop.py --no-hand          # 先只跑臂
python teleop.py --hand-only        # 再只跑手套→灵巧手
python teleop.py                    # 臂 + 手
```

## 网页面板

```bash
conda activate wuji
python server.py            # 浏览器打开 http://127.0.0.1:8800
```

页面上按顺序点: ① 拉起 CAN(首次要输 sudo 密码, 只传给 sudo 不保存) → ② 选模式(臂+手 / 仅臂 / 仅手)后启动 → ③ 开始跟随 / 暂停。
右侧显示状态、主从各关节角与落差、灵巧手状态和日志。勾"模拟模式"可不连硬件试用。
"摄像头同步"一栏: 点"开启摄像头"显示腕部(D405)和全局(ZED 左眼)实时画面, 并持续检测两路是否同步 ——
帧率/丢帧、时间戳配对偏差、画面内容延迟(对两路"运动量"做互相关, 需要两个画面里同时有运动才测得出)。
设备路径、分辨率和容差在 `config.json` 的 `cameras` 里; 算法测试: `python tests/test_cam_sync.py`。
面板默认只监听本机; `--host 0.0.0.0` 可让局域网访问, 但任何能打开页面的人都能启停机械臂。
面板只是把 `teleop.py` 当子进程管理, 命令行用法不变:

启动后停在 PAUSED 并打印主臂/从臂关节角与落差, **回车**才开始并拢。运行中: 回车=暂停/恢复, `q`+回车 或 Ctrl-C=退出。

## 握力台架(量化握力): effort 与电子秤读数同步记录

```bash
# 先在网页面板里关闭摄像头、停掉 teleop(ZED 和手同一时间只能被一个程序占用)
python tools/grip_bench.py --calibrate     # 第一次: 在 ZED 画面里点秤显示屏【数字区域】的四个角, s 保存
python tools/grip_bench.py                 # 录制, 手由手套带动, Ctrl-C 结束
python tools/grip_bench.py --drive hold    # 录制, 手保持当前姿态
python tools/grip_bench.py --no-hand       # 只录秤读数
```

网页面板里也有同样的功能("握力台架"一栏): 拍一张 ZED 画面 → 点四个角标定 → 选驱动方式 → 开始/停止录制, 实时显示读数和 effort。

ZED 左眼 60 帧/秒(2560x720 档)逐帧截显示屏并识别七段数码读数; 手指 20 个关节的 effort(电流, A)200Hz 轮询。
两者用同一个单调钟打时间戳, 写到 `runs/grip_<时间>/`: `effort.csv`、`scale.csv`、`merged.csv`(每帧一行, effort 已插值到帧时刻)、
`frames/`(每帧显示屏截图, 供核对)、`meta.json`。识别逻辑在 `sevenseg.py`, 测试: `python tests/test_sevenseg.py`。

`merged.csv` 里 `scale` 是逐帧原始读数, `scale_stable` 只保留连续出现 ≥0.18 秒(至少 3 帧)的读数 —— LCD 换数瞬间
新旧数字会叠在一起被读成不存在的数, 这些帧在 `scale_stable` 里留空。分析握力用 `scale_stable`。

**训练识别**(推荐): 标定后先「不连手」录 30 秒以上(读数多变化), 再 `python tools/ocr_train.py`(或网页上点"用最近一段录制训练")。
程序从这段录制里学出每一位数字在截图里的固定位置, 存进 `grip_bench_roi.json`; 之后按"版面模式"读: 在固定的笔画位置上量亮度,
比通用识别准, 并且能认出、丢掉换数瞬间的叠影帧(这时 `scale_stable` = 所有读出的帧)。重新点过四个角要重新录、重新训练。

读数识别的复核: `python tools/ocr_eval.py [runs/grip_...]` 用当前算法把一段录制的每帧截图重新识别, 输出
`scale_redecoded.csv` 和 `ocr_review/`(每个读数的样例图、认不出的帧、和前后帧对不上的可疑帧)。

## 状态机与安全

| 状态 | 行为 |
|---|---|
| PAUSED | 不发指令, 从臂固件保位; 手也停 |
| ALIGN | 从【从臂实测位】出发, 以 `align_vel`(0.5 rad/s)慢速并拢到主臂, 误差 < `align_tol` 才进 FOLLOW |
| FOLLOW | 全速跟随(`max_joint_vel` 硬限速 + 临界阻尼跟踪 + 前推补滞后) |
| LOST | 主臂反馈断流 >0.1s: 停发、保位。1s 内恢复自动重新 ALIGN, 超过则落到 PAUSED 需回车 |

- FOLLOW 中目标与指令落差 > `realign_tol`(主臂读数毛刺/突跳) → 退回 ALIGN, 永不跳变。
- 从臂实测位持续 0.5s 落后指令 > `follow_err_tol`(未使能/被卡住/碰撞) 或反馈失联 1s → PAUSED。
- 目标钳在 Nero 关节限位内缩 `limit_margin`。
- 退出时: 从臂保持使能停在原位; 主臂默认留在零力拖动(`leader_exit: "normal"` 则切回保位)。两臂都不会掉电下坠。

## 配置 config.json

- `arm.joint_sign` / `joint_offset`: 逐关节 ±1 与零偏。主从同向安装全 1 / 全 0; 镜像安装时把对应关节设 -1。
- `arm.follower_cmd`: `"j"`=move_j(默认, 较柔) / `"js"`=MIT 透传(更跟手, 冲击风险高, 先别用)。
- `arm.firmware`: `"auto"` 按读到的固件版本选驱动(≤1.10 default / 1.11 v111 / ≥1.12 v112)。
- `hand.side` / `glove_sn` / `hand_sn`: 空 SN = 自动连唯一设备。`disable_joints`: `"指,节;指,节"` 屏蔽坏关节。

## 文件

- `server.py` + `static/index.html` 网页面板 · `cameras.py` 相机采集与同步检测 · `teleop.py` 入口 · `motion.py` 映射/运动补偿/状态机(纯逻辑) · `arm.py` Nero 封装 + Mock · `hand.py` 手套→灵巧手
- `tools/can_up.sh` `tools/check_arms.py` · `tests/test_follow.py`
- `third_party/` pyAgxArm、wuji-retargeting(取自 stellar_amper_teleop_oversea_v3)

## 首次上真机前必须核实(代码里按 SDK 文档写的, 未在真机验证)

1. `tools/can_up.sh` 里两个序列号哪个是主臂、哪个是从臂 —— 现在的对应是预填的猜测。
2. 主臂进零力拖动后是否有重力补偿: 第一次切模式时**用手托住主臂**。
3. 主臂模式下关节角从哪路帧来(leader 专用帧 / 常规反馈帧): `arm.py` 两路都读取最新的, 用 `--no-hand` 启动后看打印的"主臂"关节角是否随手动变化。
4. 固件 ≥1.12 上 SDK 的 `set_normal_mode()` 是空操作, `leader_exit: "normal"` 可能不生效。
5. 主从同姿态时各关节方向是否一致: 启动打印里"从臂目标"应与你摆的主臂姿态对应, 不对就改 `joint_sign`。
