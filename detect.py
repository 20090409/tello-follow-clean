"""Tello Follow 主程序。默认回放内置视频，导出和本地摄像头模式不加载飞行库。"""

import argparse
import csv
import os
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import torch

from detector import WEIGHTS, detect_people, load_model
from follow import target_follow
from KalmanFilterTracker import Tracker
from preview import Preview


ROOT = Path(__file__).resolve().parent
WINDOW = "Tello Follow"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="行人检测、跟踪与控制量演示。默认只读本地视频。")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", help="本地视频路径，0 表示本机摄像头")
    sources.add_argument("--camera", action="store_true", help="本机默认摄像头")
    sources.add_argument("--tello", action="store_true", help="使用 Tello 图传，默认禁止飞行控制")
    parser.add_argument("--allow-flight", action="store_true", help="允许手动请求起飞，仅限 Tello 模式")
    parser.add_argument("--weights", choices=WEIGHTS, default="best.pt")
    parser.add_argument("--target", type=int, help="预选 ID，省略时可在预览窗口点击选人")
    parser.add_argument("--size", type=int, choices=(320, 416, 512, 640), default=512)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--export", type=Path, help="无窗口导出 MP4 和 CSV 到一个新目录")
    parser.add_argument("--limit", type=int, default=0, help="帧数上限，默认为 0 表示全部")
    a = parser.parse_args(argv)
    if a.source == "0":
        a.camera = True
    if a.allow_flight and (not a.tello or a.target is not None):
        parser.error("飞行模式必须显式选择 Tello 图传，且不能预选 ID。")
    if a.export and (a.camera or a.tello):
        parser.error("仅本地文件支持无窗口导出。")
    if a.limit < 0 or (a.target is not None and a.target < 0):
        parser.error("帧数和 ID 不能为负数。")
    a.example = not (a.source or a.camera or a.tello)
    if not a.camera and not a.tello:
        a.source = Path(a.source or ROOT / "samples" / "demo.mp4").expanduser().resolve()
        if not a.source.is_file() or a.source.suffix.lower() not in {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".m4v",
            ".webm",
        }:
            parser.error(f"需要可读取的本地视频。当前路径为 {a.source}")
    if a.device != "cpu" and not torch.cuda.is_available():
        parser.error("当前环境无法使用 CUDA。请保留默认的 CPU 模式。")
    return a


def open_recording(stack, folder, frame, fps):
    folder.mkdir(parents=True, exist_ok=True)
    movie, table = folder / "preview.mp4", folder / "control.csv"
    if movie.exists() or table.exists():
        raise FileExistsError("输出文件已存在，请另选导出目录。")
    size = (frame.shape[1], frame.shape[0])
    writer = cv2.VideoWriter(str(movie), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频 {movie}")
    stack.callback(writer.release)
    log = stack.enter_context(table.open("x", encoding="utf-8-sig", newline=""))
    rows = csv.writer(log)
    rows.writerow(("frame", "time_s", "visible_ids", "target_id", "matched", "yaw", "throttle", "pitch"))
    return writer, rows


def show(view, rendered, delay, stamp):
    cv2.imshow(WINDOW, rendered)
    key = cv2.waitKey(delay) & 255
    link = view.link
    if key in (ord("q"), ord("Q"), 27) or (link and key in (ord("l"), ord("L"))):
        return False
    try:
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False
    except cv2.error:
        return False
    if link:
        if key in (ord("t"), ord("T")) and link.request_takeoff(stamp):
            view.target = None
        if key == 32:
            view.target = None
    elif key == 32:
        view.paused = not view.paused
    return True


def run(a, model):
    tracker = Tracker()
    link = writer = None
    index = matched = total = 0
    fps = 30.0
    wait_for_click = a.source is not None and not (a.camera or a.tello or a.export) and a.target is None
    with ExitStack() as stack:
        if not a.export:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            stack.callback(cv2.destroyAllWindows)
        if a.tello:
            from tello_link import TelloLink

            link = TelloLink(a.allow_flight)
            stack.callback(link.close)
            link.open()
        else:
            cap = cv2.VideoCapture(0 if a.camera else str(a.source))
            stack.callback(cap.release)
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头或视频。")
            if not a.camera:
                total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                rate = cap.get(cv2.CAP_PROP_FPS)
                if 0 < rate <= 240:
                    fps = rate

        view = Preview(a, link)
        if not a.export:
            cv2.setMouseCallback(WINDOW, view.mouse)
        while not a.limit or index < a.limit:
            start = time.monotonic()
            if link:
                stamp, frame = link.read()
            else:
                stamp = start
                ok, frame = cap.read()
                if not ok:
                    if not index or a.camera:
                        raise RuntimeError("未能读取画面。")
                    break
            index += 1
            visible = tracker.update(detect_people(model, frame, a.size))
            if wait_for_click and visible:
                wait_for_click = False
                view.paused = True

            while True:
                if (
                    link
                    and link.flying
                    and (
                        view.target not in visible
                        or time.monotonic() - stamp > 0.5
                        or stamp < link.ready_at
                    )
                ):
                    view.target = None
                hit = view.target in visible
                command = target_follow(visible[view.target][0] if hit else None, frame.shape)
                if link:
                    link.update(stamp, command)
                rendered = view.draw(frame, visible, command, index, total)
                if a.export:
                    if writer is None:
                        writer, rows = open_recording(stack, a.export, rendered, fps)
                    writer.write(rendered)
                    matched += int(hit)
                    rows.writerow(
                        (
                            index,
                            round((index - 1) / fps, 4),
                            " ".join(map(str, visible)),
                            view.target,
                            int(hit),
                            round(command.yaw, 5),
                            round(command.throttle, 5),
                            round(command.pitch, 5),
                        )
                    )
                    if index % 50 == 0:
                        print(f"已处理 {index} 帧")
                    break
                delay = (
                    45
                    if view.paused
                    else max(1, min(100, int(1000 * (1 / fps - time.monotonic() + start))))
                )
                if not show(view, rendered, delay, stamp):
                    return
                if not view.paused:
                    break
    if a.export:
        print(f"完成 {index} 帧，指定 ID 匹配 {matched} 帧。结果保存在 {a.export.resolve()}")


if __name__ == "__main__":
    args = parse_args()
    print("Tello 图传模式" if args.tello else "本地模式，不连接无人机。")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cv2.setNumThreads(0)
    network = load_model(args.weights, args.device)
    print(f"已载入 {args.weights}，使用 {args.device}。")
    run(args, network)
