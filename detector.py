# Detection preprocessing and suppression adapted from YOLOv5 by Ultralytics, GPL-3.0.
"""本地加载项目的两份权重，返回通过非极大值抑制的行人框和分数。"""

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import nms

from models.common import Bottleneck, C3, Concat, Conv, Focus, SPP, SPPF
from models.yolo import Detect, Model


WEIGHTS = {
    "best.pt": "83cfb0e9368766f7f8fc0a77c50f016a76e5529381f64049c01e1eef735ea432",
    "yolov5s.pt": "8b3b748c1e592ddd8868022e8732fde20025197328490623cc16c6f24d0782ee",
}


def load_model(name, device="cpu"):
    """旧权重包含完整模型。校验同一份字节后，只允许所需的网络层和 NumPy 类型。"""
    if name not in WEIGHTS:
        raise ValueError(f"未登记的权重 {name}")
    data = (Path(__file__).resolve().parent / "weights" / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS[name]:
        raise ValueError(f"权重校验失败，请用备份中的原始文件恢复 {name}")
    allowed = [
        Model,
        Detect,
        Focus,
        Conv,
        C3,
        Bottleneck,
        SPP,
        SPPF,
        Concat,
        nn.Sequential,
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.SiLU,
        nn.ModuleList,
        nn.MaxPool2d,
        nn.Upsample,
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    if model.names[0] != "person":
        raise ValueError("权重的第 0 类应为 person")
    for layer in model.modules():
        if isinstance(layer, Conv) and hasattr(layer, "bn"):
            layer.conv = nn.utils.fuse_conv_bn_eval(layer.conv, layer.bn)
            layer.bn = nn.Identity()
        elif isinstance(layer, nn.Upsample) and not hasattr(layer, "recompute_scale_factor"):
            layer.recompute_scale_factor = None
        elif isinstance(layer, Detect):
            layer.stride = layer.stride.float().to(device)
    return model.to(device)


def letterbox(frame, size):
    """等比缩放，按模型步幅 32 填充。"""
    h, w = frame.shape[:2]
    gain = size / max(h, w)
    nw, nh = max(1, round(w * gain)), max(1, round(h * gain))
    dw, dh = (size - nw) % 32, (size - nh) % 32
    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(
        frame, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )


@torch.inference_mode()
def detect_people(model, frame, size=512):
    image = letterbox(frame, size)
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    x = torch.from_numpy(rgb).to(next(model.parameters()).device).float().div_(255)[None]
    pred = model(x)[0]
    pred = pred[pred[:, 4] > 0.5]
    scores, classes = (pred[:, 5:] * pred[:, 4:5]).max(1)
    valid = (classes == 0) & (scores > 0.5)
    pred, scores = pred[valid], scores[valid]
    if not len(pred):
        return []
    half = pred[:, 2:4] / 2
    boxes = torch.cat((pred[:, :2] - half, pred[:, :2] + half), 1)
    keep = nms(boxes, scores, iou_threshold=0.45)[:300]
    boxes, scores = boxes[keep], scores[keep]
    h, w = frame.shape[:2]
    ih, iw = image.shape[:2]
    gain = min(ih / h, iw / w)
    boxes[:, [0, 2]] -= (iw - w * gain) / 2
    boxes[:, [1, 3]] -= (ih - h * gain) / 2
    boxes = (boxes / gain).round()
    boxes[:, 0::2].clamp_(0, w)
    boxes[:, 1::2].clamp_(0, h)
    pairs = zip(reversed(boxes.int().tolist()), reversed(scores.tolist()))
    return [(tuple(b), s) for b, s in pairs if b[2] > b[0] and b[3] > b[1]]
