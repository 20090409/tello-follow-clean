"""按中心距离进行匈牙利匹配，再按原项目的二维卡尔曼方程更新轨迹。

Adapted from Srini Ananthakrishnan's kalman_filter_multi_object_tracking (2017).
https://github.com/srianant/kalman_filter_multi_object_tracking
"""

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


class KalmanFilter:
    """保留原项目的状态转移、初始协方差和逐次取整。观测矩阵为单位阵。"""

    def __init__(self):
        self.state = np.zeros(2)
        self.P = np.eye(2) * 3.0
        self.F = np.array([[1.0, 0.005], [0.0, 1.0]])

    def update(self, center):
        predicted = np.round(self.F @ self.state)
        covariance = self.F @ (self.P @ self.F.T) + np.eye(2)
        innovation = covariance + np.eye(2)
        gain = covariance @ np.linalg.inv(innovation)
        if center is not None:
            predicted = np.round(predicted + gain @ (center - predicted))
        self.P = covariance - gain @ (innovation @ gain.T)
        self.state = predicted
        return predicted


class Track:
    def __init__(self, ident, center, trace_length):
        self.ident = ident
        self.prediction = center
        self.filter = KalmanFilter()
        self.missed = 0
        self.trace = deque(maxlen=trace_length)


class Tracker:
    def __init__(self, dist_thresh=100, max_frames_to_skip=30, max_trace_length=15):
        self.threshold = dist_thresh
        self.max_missed = max_frames_to_skip
        self.trace_length = max_trace_length
        self.next_id = 0
        self.tracks = []

    def _add(self, center):
        self.tracks.append(Track(self.next_id, center, self.trace_length))
        self.next_id += 1

    def update(self, observations):
        """输入 [(框, 分数), ...]，只返回本帧成功匹配的 ID、框、分数与轨迹。"""
        centers = np.array(
            [((x1 + x2) // 2, (y1 + y2) // 2) for (x1, y1, x2, y2), _ in observations], dtype=float
        ).reshape(-1, 2)
        if not self.tracks:
            for center in centers:
                self._add(center)

        assigned = {}
        if self.tracks and len(centers):
            cost = 0.5 * cdist([t.prediction for t in self.tracks], centers)
            rows, cols = linear_sum_assignment(cost)
            assigned = {i: j for i, j in zip(rows, cols) if cost[i, j] <= self.threshold}

        visible = {}
        for i, track in enumerate(self.tracks):
            j = assigned.get(i)
            track.prediction = track.filter.update(None if j is None else centers[j])
            track.trace.append(track.prediction)
            if j is None:
                track.missed += 1
            else:
                track.missed = 0
                box, score = observations[j]
                visible[track.ident] = box, score, track.trace

        # 保留短暂被遮挡的轨迹供再次匹配，但不给控制器传递旧框。
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        used = set(assigned.values())
        for j, center in enumerate(centers):
            if j not in used:
                self._add(center)
        return visible
