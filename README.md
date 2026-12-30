# Tello Follow 精简版

双击 `run_demo.cmd` 运行项目自带的双人录像。这个目录自带权重、模型代码和示例，不依赖旧项目的文件位置。默认只做本地推理，不连接无人机。

## 快速开始

1. 等待检测到人后画面自动暂停。点击青色框选人，选中后框会变黄，视频继续播放。
2. 右键取消，空格暂停或继续，按 Q 或 Esc 退出。示例中红色框、白色 ID 和部分轨迹来自旧录像。本轮编号在青色或黄色框底部。
3. 右侧显示偏航、升降和俯仰。未选人或当帧没有匹配框时，本地控制量为零。录像不会根据这些数值改变运动。

在本文件所在目录打开 PowerShell。每次选择一条命令。

| 用途 | 命令 |
| --- | --- |
| 演示双人跟踪 | `.\run_demo.cmd` |
| 本地摄像头 | `.\run_demo.cmd --camera` |
| 使用自己的视频 | `.\run_demo.cmd --source "D:\视频\测试.mp4"` |
| 用通用模型识别人 | `.\run_demo.cmd --weights yolov5s.pt` |
| 降低推理尺寸 | `.\run_demo.cmd --size 416` |
| 预选样例中的 ID 1，导出视频和逐帧记录 | `.\run_demo.cmd --target 1 --export .\runs\demo01` |
| 查看所有参数 | `.\run_demo.cmd --help` |

导出时不弹窗。输出文件为 `preview.mp4` 和 `control.csv`。重复运行请换新目录。CSV 用 `matched` 表示当前帧是否匹配，`yaw`、`throttle`、`pitch` 为归一化控制量。更换视频、模型或推理尺寸后，编号可能改变。

## 环境

本机已使用 Windows、Python 3.10.18、PyTorch 2.10.0 CPU 运行。启动器先找项目下的 `.venv`，再找本机已有的 `D:\software\Anaconda3\envs\LLM`，最后尝试 PATH 中的 Python。`requirements.txt` 包含本地预览和 Tello 图传所需的 8 项直接依赖。请先联网安装，再切换到无人机 Wi-Fi。中文预览使用 Windows 微软雅黑。

在 Windows x64 上使用 Python 3.10 创建独立环境。以下命令在项目根目录执行。已有 `.venv` 时可跳过第一行。请使用带窗口功能的 `opencv-python`，避免在同一环境混装无界面的 headless 版本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\run_demo.cmd
```

## 保留的代码

| 路径 | 用途 |
| --- | --- |
| `detect.py` | 命令行入口、读帧、预览和导出 |
| `detector.py`、`models\` | YOLOv5 权重加载、检测层、预处理和非极大值抑制 |
| `KalmanFilterTracker.py` | 原有的卡尔曼滤波、匈牙利匹配和编号管理 |
| `follow.py` | 根据当前框计算控制量，保留原有比例系数和俯仰阈值 |
| `preview.py` | 鼠标选人和中文状态栏，替代旧的 PySimpleGUI 输入框 |
| `tello_link.py` | 可选的 Tello 图传和飞行接口 |
| `weights\` | 原项目根目录的 `best.pt` 与 `yolov5s.pt`，文件内容未改 |
| `samples\demo.mp4` | 原项目 `runs\detect\exp58\udp_.mp4` 的副本 |

本版按检测和跟踪用途精简。训练、评估、分类、分割、模型导出、其他网络结构和历史实验记录保留在原项目与完整备份中。加载器只接受随包两份权重，更新模型时需要核对兼容性和文件摘要。

## 与原项目的主要差异

- 本地视频、摄像头和 Tello 使用不同入口。`--source 0` 和 `--camera` 均使用电脑摄像头。默认样例使用单类 `best.pt`，推理尺寸为 512。
- 检测分数高于 0.5 的人框与中心点同步筛选。跟踪器在空帧继续更新，批量清理过期轨迹。当前帧未匹配时不复用旧框。
- 使用内置样例、默认权重和 ID 1 完成全片回归测试。341 帧的控制记录与精简前的离线版本逐行一致，298 帧匹配，43 帧未匹配。这是行为一致性检查，不能据此推算跟踪准确率。

## 可选真机接口

**图传和飞行没有经过实机验证。** `tellopy` 和 `av` 已纳入 `requirements.txt`，无需另装图传依赖。原版自动起飞逻辑已从本副本移除。只有显式选择 `--tello` 才加载通信库，单独选择图传不会发出起飞指令。

飞行接口另受 `--allow-flight` 和人工按键控制。启用后按 T 会向实机请求起飞。请求后会清空目标，需重新点选。丢失匹配时取消跟随。L、Q 或正常退出会在本程序曾请求起飞的情况下尝试发送降落请求。通信中断、进程被终止或设备拒绝指令时，程序无法保证实际降落。该接口只做过模拟检查，未验证真实图传延迟、飞行响应或接管过程。设备操作请核对 [Tello 官方手册及安全指南](https://www.ryzerobotics.com/tello/downloads)。

## 来源与许可

本项目从原有 tello-follow 工程精简而来。检测代码基于 Ultralytics YOLOv5 v7.0，保留 `LICENSE` 与 `CITATION.cff`。跟踪器沿用 Srini Ananthakrishnan 的卡尔曼跟踪实现，出处见模块头部。
