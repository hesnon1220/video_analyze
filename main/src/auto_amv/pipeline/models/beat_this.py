# Beat This! inference network (final0 configuration).
# Adapted from https://github.com/CPJKU/beat_this (beat_this/model/beat_tracker.py, roformer.py).
# The transformer was adapted upstream from https://github.com/lucidrains/BS-RoFormer (MIT License,
# Copyright (c) 2023 Phil Wang). einops and rotary_embedding_torch were replaced with plain PyTorch.
#
# MIT License
#
# Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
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

HEAD = 32


def _rotary(length: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (10000 ** (torch.arange(0, HEAD, 2, device=device).float() / HEAD))
    angles = torch.outer(torch.arange(length, device=device).float(), freqs)
    angles = torch.stack((angles, angles), -1).flatten(-2)
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, table) -> torch.Tensor:
    cos, sin = table
    pairs = x.reshape(x.shape[0], x.shape[1], x.shape[2], HEAD // 2, 2)
    turned = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
    return x * cos.to(x.dtype) + turned * sin.to(x.dtype)


class _Norm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.scale = size ** 0.5
        self.gamma = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class _FeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(_Norm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Identity(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, x):
        return self.net(x)


class _Attention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.heads = dim // HEAD
        self.norm = _Norm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_gates = nn.Linear(dim, self.heads)
        self.to_out = nn.Sequential(nn.Linear(dim, dim, bias=False))

    def forward(self, x, table):
        x = self.norm(x)
        batch, steps = x.shape[0], x.shape[1]
        q, k, v = self.to_qkv(x).reshape(batch, steps, 3, self.heads, HEAD).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(_rotate(q, table), _rotate(k, table), v)
        out = out * self.to_gates(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return self.to_out(out.transpose(1, 2).flatten(2))


class _Partial(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attnF, self.ffF = _Attention(dim), _FeedForward(dim)
        self.attnT, self.ffT = _Attention(dim), _FeedForward(dim)

    def forward(self, x):
        b, c, f, t = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        x = x.permute(0, 3, 2, 1).flatten(0, 1)
        x = x + self.attnF(x, _rotary(f, x.device))
        x = x + self.ffF(x)
        x = x.reshape(b, t, f, c).permute(0, 2, 1, 3).flatten(0, 1)
        x = x + self.attnT(x, _rotary(t, x.device))
        x = x + self.ffT(x)
        return x.reshape(b, f, t, c).permute(0, 3, 1, 2)


class _Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.partial = _Partial(dim)
        self.conv2d = nn.Conv2d(dim, dim * 2, (2, 3), stride=(2, 1), padding=(0, 1), bias=False)
        self.norm = nn.BatchNorm2d(dim * 2)

    def forward(self, x):
        return F.gelu(self.norm(self.conv2d(self.partial(x))))


class _Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn1d = nn.BatchNorm1d(128)
        self.conv2d = nn.Conv2d(1, 32, (4, 3), stride=(4, 1), padding=(0, 1), bias=False)
        self.bn2d = nn.BatchNorm2d(32)

    def forward(self, x):
        x = self.bn1d(x.transpose(1, 2)).unsqueeze(1)
        return F.gelu(self.bn2d(self.conv2d(x)))


class _Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = _Stem()
        self.blocks = nn.Sequential(_Block(32), _Block(64), _Block(128))
        self.linear = nn.Linear(1024, 512)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.linear(x.flatten(1, 2).transpose(1, 2))


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([_Attention(512), _FeedForward(512)]) for _ in range(6)])
        self.norm = _Norm(512)

    def forward(self, x):
        table = _rotary(x.shape[1], x.device)
        for attn, ff in self.layers:
            x = attn(x, table) + x
            x = ff(x) + x
        return self.norm(x)


class BeatThis(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = _Frontend()
        self.transformer_blocks = _Transformer()
        self.task_heads = nn.Module()
        self.task_heads.beat_downbeat_lin = nn.Linear(512, 2)

    def forward(self, x):
        """Log-mel [B, T, 128] -> logits [B, T, 2] (beat, downbeat)."""
        out = self.task_heads.beat_downbeat_lin(self.transformer_blocks(self.frontend(x))).float()
        return torch.stack((out[..., 0] + out[..., 1], out[..., 1]), -1)
