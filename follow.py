"""从本帧匹配框计算归一化控制量。此模块不导入设备库。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    yaw: float = 0.0
    throttle: float = 0.0
    pitch: float = 0.0


def saturation(x):
    return max(-1.0, min(x, 1.0))


def target_follow(box, frame_shape):
    """保留原 target_follow 的参考点、增益和俯仰阈值。空框一律归零。"""
    if box is None:
        return Command()
    x1, y1, x2, y2 = box
    h, w = frame_shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if not (0 < bw <= w and 0 < bh <= h):
        return Command()
    yaw = saturation(0.001 * ((x1 + x2) / 2 - w * 0.5))
    throttle = saturation(-0.005 * ((y1 + y2) / 2 - h * 0.4))
    pitch = 0.0 if h - bh < 0.1 * h or w - bw < 0.1 * w else 0.45
    return Command(yaw, throttle, pitch)
