# YOLOv5 by Ultralytics, GPL-3.0. Simplified detection-only forward pass.
"""仅保留 YOLOv5 检测头和跨层连接。"""

import torch
from torch import nn


class Detect(nn.Module):
    def forward(self, features):
        outputs = []
        for i, layer in enumerate(self.m):
            x = layer(features[i])
            bs, _, h, w = x.shape
            x = x.view(bs, self.na, self.no, h, w).permute(0, 1, 3, 4, 2).contiguous()
            ys = torch.arange(h, device=x.device, dtype=x.dtype)
            xs = torch.arange(w, device=x.device, dtype=x.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            grid = torch.stack((xx, yy), 2).view(1, 1, h, w, 2) - 0.5
            stride = self.stride[i]
            anchors = (self.anchors[i] * stride).view(1, self.na, 1, 1, 2)
            xy, wh, scores = x.sigmoid().split((2, 2, self.nc + 1), 4)
            xy = (xy * 2 + grid) * stride
            wh = (wh * 2) ** 2 * anchors
            outputs.append(torch.cat((xy, wh, scores), 4).view(bs, -1, self.no))
        return torch.cat(outputs, 1)


class Model(nn.Module):
    def forward(self, x):
        saved = []
        for layer in self.model:
            source = layer.f
            if isinstance(source, int):
                if source != -1:
                    x = saved[source]
            else:
                x = [x if j == -1 else saved[j] for j in source]
            x = layer(x)
            saved.append(x if layer.i in self.save else None)
        return x
