"""使用 OpenCV 接收点击，使用 Pillow 在预览和导出画面中渲染中文。"""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Preview:
    """左侧为视频，右侧为本次运行的状态和模拟输出。"""

    height, side = 600, 288
    cyan = (61, 229, 219)
    amber = (255, 197, 77)
    pale = (236, 243, 249)
    muted = (159, 180, 203)
    dark = (17, 28, 44)

    def __init__(self, a, link=None):
        self.link = link
        self.args = a
        self.target = a.target
        self.paused = False
        self.hits = []
        self.width = 0
        fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        self.fonts = {
            size: ImageFont.truetype(str(fonts / ("msyhbd.ttc" if size in (20, 24) else "msyh.ttc")), size)
            for size in (15, 16, 18, 20, 24)
        }

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.target = None
        if event == cv2.EVENT_LBUTTONDOWN:
            inside = [
                ((x2 - x1) * (y2 - y1), ident)
                for x1, y1, x2, y2, ident in self.hits
                if x1 <= x <= x2 and y1 <= y <= y2
            ]
            if inside:
                self.target = min(inside)[1]
                self.paused = False

    def draw(self, frame, visible, command, index, total):
        h, w = frame.shape[:2]
        ratio = min(980 / w, self.height / h)
        iw, ih = max(2, int(w * ratio) // 2 * 2), max(2, int(h * ratio) // 2 * 2)
        if not self.width:
            self.width = iw
        iw = min(iw, self.width)
        ox, oy = (self.width - iw) // 2, (self.height - ih) // 2
        canvas = Image.new("RGB", (self.width + self.side, self.height), self.dark)
        im = cv2.resize(frame, (iw, ih), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (ox, oy))
        draw = ImageDraw.Draw(canvas)

        def xy(x, y):
            return ox + int(x * iw / w), oy + int(y * ih / h)

        self.hits = []
        for ident in sorted(visible, key=lambda i: i == self.target):
            (x1, y1, x2, y2), score, trace = visible[ident]
            box = (*xy(x1, y1), *xy(x2, y2))
            chosen = ident == self.target
            color = self.amber if chosen else self.cyan
            self.hits.append((*box, ident))
            draw.rectangle(box, outline=color, width=4 if chosen else 3)
            # 新 ID 放在框底部，与历史画面上方的红色类别标注分开。
            label = f"ID {ident}   {score:.0%}"
            tw = int(draw.textlength(label, font=self.fonts[15])) + 16
            left, top = max(0, min(box[0], self.width - tw)), max(0, box[3] - 29)
            draw.rectangle((left, top, left + tw, top + 28), fill=color)
            draw.text((left + 8, top + 3), label, font=self.fonts[15], fill=self.dark)
            points = [xy(*p) for p in trace]
            for p, q in zip(points, points[1:]):
                if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < (30 * ratio) ** 2:
                    draw.line((p, q), fill=color, width=4)
            if chosen:
                cx, cy = xy((x1 + x2) / 2, (y1 + y2) / 2)
                draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=color, outline=self.dark, width=2)

        base = self.width

        def text(x, y, val, size=16, color=self.pale):
            draw.text((base + x, y), val, fill=color, font=self.fonts[size])

        def rule(y):
            draw.line((base + 22, y, base + 266, y), fill=(56, 74, 95))

        text(22, 18, "无人机视觉跟踪", 24)
        if self.link is None:
            text(22, 57, "本地模拟    未连接无人机", 16, self.cyan)
        elif self.link.flying:
            text(22, 57, "已请求起飞    L 降落退出", 16, self.amber)
        elif self.link.allow_flight:
            text(22, 57, "已启用飞行    T 请求起飞", 16, self.amber)
        else:
            text(22, 57, "Tello 图传    仅模拟控制量", 16, self.cyan)
        rule(96)
        status = (
            ("点击行人框选择目标" if self.paused else "尚未选择目标")
            if self.target is None
            else f"ID {self.target}    " + ("跟踪中" if self.target in visible else "未匹配")
        )
        text(22, 116, status, 20, self.amber)
        text(22, 154, f"本帧匹配 {len(visible)} 人     {self.args.weights}", 16, self.muted)
        rule(195)
        for k, (label, value) in enumerate(
            [("偏航", command.yaw), ("升降", command.throttle), ("俯仰", command.pitch)]
        ):
            y = 214 + k * 64
            text(22, y, label, 18)
            text(197, y, f"{value:+.3f}", 18, self.cyan)
            center = base + 144
            draw.rectangle((base + 22, y + 34, base + 266, y + 40), fill=(55, 74, 95))
            end = center + int(122 * value)
            draw.rectangle((min(center, end), y + 34, max(center, end), y + 40), fill=self.cyan)
            draw.line((center, y + 30, center, y + 44), fill=self.pale, width=2)
        rule(416)
        text(22, 434, "黄色为选中目标，青色为其他人", 15)
        if self.args.example:
            text(22, 462, "红框和框内白字来自原录像", 15, self.muted)
        elif self.link and self.link.flying:
            text(22, 462, "起飞后需重新选人，丢失即取消", 15, self.muted)
        if self.args.export:
            text(22, 503, "仅记录模拟值，未匹配时归零", 15, self.muted)
        else:
            text(22, 503, "左键选人    右键取消    Q 退出", 15)
            if self.link:
                text(22, 531, "空格取消跟随", 15, self.muted)
            else:
                text(22, 531, "空格继续播放" if self.paused else "空格暂停", 15, self.muted)
        text(22, 566, f"第 {index} 帧" + (f"   /   {total}" if total else ""), 15, self.muted)
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
