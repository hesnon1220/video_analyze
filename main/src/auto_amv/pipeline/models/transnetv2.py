# TransNetV2 inference network.
# Adapted from https://github.com/soCzech/TransNetV2 (inference-pytorch/transnetv2_pytorch.py).
# Training-only options were removed and the window lookup was rewritten for ONNX export.
#
# MIT License
#
# Copyright (c) 2020 Tomáš Souček
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

WINDOW = 101


def _lookup(x: torch.Tensor) -> torch.Tensor:
    """Similarity of every frame with its neighbours."""
    x = F.normalize(x, p=2, dim=2)
    padded = F.pad(torch.bmm(x, x.transpose(1, 2)), (WINDOW // 2, WINDOW // 2))
    batch, steps = x.shape[0], x.shape[1]
    rows = torch.arange(steps, device=x.device).view(1, steps, 1)
    index = rows + torch.arange(WINDOW, device=x.device).view(1, 1, WINDOW)
    return torch.gather(padded, 2, index.expand(batch, steps, WINDOW))


class _Conv(nn.Module):
    def __init__(self, inputs: int, filters: int, dilation: int):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv3d(inputs, 2 * filters, (1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.Conv3d(2 * filters, filters, (3, 1, 1), dilation=(dilation, 1, 1), padding=(dilation, 0, 0),
                      bias=False),
        ])

    def forward(self, x):
        return self.layers[1](self.layers[0](x))


class _Dilated(nn.Module):
    def __init__(self, inputs: int, filters: int, activate: bool):
        super().__init__()
        for d in (1, 2, 4, 8):
            setattr(self, f"Conv3D_{d}", _Conv(inputs, filters, d))
        self.bn = nn.BatchNorm3d(filters * 4, eps=1e-3)
        self.activate = activate

    def forward(self, x):
        x = self.bn(torch.cat([self.Conv3D_1(x), self.Conv3D_2(x), self.Conv3D_4(x), self.Conv3D_8(x)], 1))
        return F.relu(x) if self.activate else x


class _Stack(nn.Module):
    def __init__(self, inputs: int, filters: int):
        super().__init__()
        self.DDCNN = nn.ModuleList([_Dilated(inputs, filters, True), _Dilated(filters * 4, filters, False)])
        self.pool = nn.AvgPool3d((1, 2, 2))

    def forward(self, x):
        first = self.DDCNN[0](x)
        return self.pool(F.relu(self.DDCNN[1](first)) + first)


class _FrameSimilarity(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.projection = nn.Linear(inputs, 128)
        self.fc = nn.Linear(WINDOW, 128)

    def forward(self, blocks):
        x = torch.cat([b.mean(dim=(3, 4)) for b in blocks], 1).transpose(1, 2)
        return F.relu(self.fc(_lookup(self.projection(x))))


class _ColorHistograms(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(WINDOW, 128)

    def forward(self, frames):
        batch, steps = frames.shape[0], frames.shape[1]
        q = torch.div(frames.reshape(batch * steps, -1, 3).long(), 32, rounding_mode="floor")
        bins = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
        hist = torch.zeros(batch * steps, 512, dtype=torch.float32, device=frames.device)
        hist = hist.scatter_add(1, bins, torch.ones_like(bins, dtype=torch.float32))
        return F.relu(self.fc(_lookup(hist.reshape(batch, steps, 512))))


class TransNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.SDDCNN = nn.ModuleList([_Stack(3, 16), _Stack(64, 32), _Stack(128, 64)])
        self.frame_sim_layer = _FrameSimilarity(448)
        self.color_hist_layer = _ColorHistograms()
        self.fc1 = nn.Linear(256 * 18 + 256, 1024)
        self.cls_layer1 = nn.Linear(1024, 1)
        self.cls_layer2 = nn.Linear(1024, 1)

    def forward(self, frames):
        """uint8 RGB [B, 100, 27, 48, 3] -> probabilities [B, 100, 2] (cut, transition)."""
        x = frames.permute(0, 4, 1, 2, 3).float() / 255.0
        blocks = []
        for block in self.SDDCNN:
            x = block(x)
            blocks.append(x)
        x = x.permute(0, 2, 3, 4, 1).flatten(2)
        x = torch.cat([self.color_hist_layer(frames), self.frame_sim_layer(blocks), x], 2)
        x = F.relu(self.fc1(x))
        return torch.sigmoid(torch.cat([self.cls_layer1(x), self.cls_layer2(x)], 2))
