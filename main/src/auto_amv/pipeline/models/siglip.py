# SigLIP 2 base (patch16, 224) inference network.
# Written to load the weights of google/siglip2-base-patch16-224 (Apache-2.0, Google).
# The architecture follows the SigLIP implementation in Hugging Face Transformers (Apache-2.0).
# Attention projections are stored fused as qkv to keep the graph small.
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, HEADS, LAYERS, HIDDEN = 768, 12, 12, 3072
VOCAB, LENGTH, SIZE, PATCH = 256000, 64, 224, 16


def _norm() -> nn.LayerNorm:
    return nn.LayerNorm(DIM, eps=1e-6)


def _heads(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], x.shape[1], HEADS, DIM // HEADS).transpose(1, 2)


def _merge(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], DIM)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = _norm(), _norm()
        self.qkv, self.proj = nn.Linear(DIM, DIM * 3), nn.Linear(DIM, DIM)
        self.fc1, self.fc2 = nn.Linear(DIM, HIDDEN), nn.Linear(HIDDEN, DIM)

    def forward(self, x):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        x = x + self.proj(_merge(F.scaled_dot_product_attention(_heads(q), _heads(k), _heads(v))))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer() for _ in range(LAYERS)])
        self.norm = _norm()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, DIM, PATCH, stride=PATCH)
        self.position = nn.Parameter(torch.zeros(1, (SIZE // PATCH) ** 2, DIM))
        self.encoder = _Encoder()
        self.query = nn.Parameter(torch.zeros(1, 1, DIM))
        self.kv, self.proj = nn.Linear(DIM, DIM * 2), nn.Linear(DIM, DIM)
        self.norm = _norm()
        self.fc1, self.fc2 = nn.Linear(DIM, HIDDEN), nn.Linear(HIDDEN, DIM)

    def forward(self, pixels):
        """RGB [B, 3, 224, 224] in [-1, 1] -> unit vectors [B, 768]."""
        x = self.patch(pixels).flatten(2).transpose(1, 2) + self.position
        x = self.encoder(x)
        k, v = self.kv(x).chunk(2, -1)
        q = _heads(self.query.expand(x.shape[0], 1, DIM))
        h = self.proj(_merge(F.scaled_dot_product_attention(q, _heads(k), _heads(v))))
        h = h + self.fc2(F.gelu(self.fc1(self.norm(h)), approximate="tanh"))
        return F.normalize(h[:, 0].float(), dim=-1)


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, DIM)
        self.position = nn.Parameter(torch.zeros(1, LENGTH, DIM))
        self.encoder = _Encoder()
        self.head = nn.Linear(DIM, DIM)

    def forward(self, ids):
        """Token ids [B, 64] -> unit vectors [B, 768]."""
        x = self.encoder(self.tokens(ids) + self.position)
        return F.normalize(self.head(x[:, -1]).float(), dim=-1)
