"""One token per square, 2D rotary attention, a move pointer and an outcome head."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import DESTINATIONS


@dataclass(frozen=True)
class Config:
    attacks: bool
    width: int = 128
    layers: int = 6
    heads: int = 4


def rotation_matrices(dim: int, base: float = 100.0) -> torch.Tensor:
    """Fixed per-square row-vector rotations. First half file, second half rank."""
    if dim % 4:
        raise ValueError("2D RoPE requires a head dimension divisible by four")
    squares = torch.arange(64)
    coords = torch.stack((squares % 8, squares // 8), dim=1)
    frequency = base ** (-torch.arange(dim // 4) / (dim // 4))
    angle = (coords[:, :, None] * frequency).flatten(1)
    rot = torch.zeros(64, dim, dim)
    i = torch.arange(0, dim, 2)
    rot[:, i, i] = rot[:, i + 1, i + 1] = angle.cos()
    rot[:, i, i + 1] = angle.sin()
    rot[:, i + 1, i] = -angle.sin()
    return rot


def features() -> torch.Tensor:
    # A fixed lookup table avoids many small bitwise kernels per training step.
    codes = torch.arange(65536)
    occupant = F.one_hot(codes & 15, 16)
    attacks = (codes[:, None] >> torch.arange(4, 16)) & 1
    return torch.cat((occupant, attacks), 1).float()


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.mix = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x, rotation, inspect):
        b, n, d = x.shape
        h, k = self.heads, d // self.heads
        # Project a square-major view so all heads share one 32x32 rotation
        # per square, independent of batch size. Values are never rotated.
        qkv = self.qkv(self.norm(x)).transpose(0, 1)
        qk, v = qkv.split([2 * d, d], dim=-1)
        rotated = torch.bmm(qk.reshape(n, b * 2 * h, k), rotation)
        q, key = rotated.view(n, b, 2, h, k).permute(2, 1, 3, 0, 4).unbind(0)
        v = v.reshape(n, b, h, k).permute(1, 2, 0, 3)
        weights = None
        if inspect:
            weights = ((q @ key.transpose(-2, -1)) / math.sqrt(k)).softmax(-1)
            update = weights @ v
        else:
            update = F.scaled_dot_product_attention(q, key, v)
        x = x + self.mix(update.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(x), weights


class Policy(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.register_buffer("lookup", features(), persistent=False)
        self.register_buffer("rotation", rotation_matrices(d // cfg.heads), persistent=False)
        self.input = nn.Linear(28, d)
        self.square = nn.Parameter(torch.randn(1, 64, d) * 0.08)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.pointer = nn.Linear(d, 128)
        self.promote = nn.Linear(d, 3 * 64)
        self.outcome = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

    def forward(self, tokens, *, inspect=False, hide_attacks=False):
        mask = 65535 if self.cfg.attacks and not hide_attacks else 15
        x = self.input(self.lookup[tokens.int() & mask]) + self.square
        maps, states = [], []
        if inspect:
            states.append(x)
        for block in self.blocks:
            x, attn = block(x, self.rotation, inspect)
            if inspect:
                maps.append(attn)
                states.append(x)
        policy, wdl = self.readout(x)
        if inspect:
            return policy, wdl, torch.stack(maps, dim=1), states
        return policy, wdl

    def readout(self, x):
        """Project a residual state using the final trained decoder (an untuned logit lens)."""
        x = self.norm(x)
        src, dst = self.pointer(x).chunk(2, dim=-1)
        # Three extra sets of destination keys for the eight promotion squares.
        extra = self.promote(x[:, -8:]).view(-1, 8, 3, 64).transpose(1, 2).reshape(-1, 24, 64)
        dst = torch.cat((dst, extra), dim=1)
        policy = (src @ dst.transpose(1, 2)).reshape(-1, 64 * DESTINATIONS) / 8
        wdl = self.outcome(x.mean(dim=1))
        return policy, wdl


def legal_scores(logits, legal):
    """Score only listed actions. Padding (-1) is impossible to select."""
    return logits.gather(1, legal.long().clamp_min(0)).float().masked_fill(legal < 0, -torch.inf)


def save(path: Path, model: Policy, metadata: dict):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"config": asdict(model.cfg), "state": model.state_dict(), "metadata": metadata}, tmp)
    tmp.replace(path)


def load(path, device="cpu"):
    """Load a native training checkpoint or a standalone TinyChess Hub export."""
    if Path(path).suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            config = json.loads(f.metadata()["config"])
            keys = f.keys()  # safe_open handles are not directly iterable.
            state = {key: f.get_tensor(key) for key in keys}
    else:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        config, state = checkpoint["config"], checkpoint["state"]
    model = Policy(Config(**config))
    model.load_state_dict(state)
    return model.to(device).eval()
