"""Weights that can be stored in 4 or 8 bits, and the packed model file.

During the last part of training the weights are rounded on every forward pass,
so the model learns to work with the values that end up in the file.

File: "KILO", header length (uint32), JSON config, then for every weight in
model order its steps (float16, one per row) followed by the rounded values
(one byte each, or two to a byte at 4 bits). No compression.
"""

import json
import struct

import numpy as np
import torch
from torch import nn

MAGIC = b"KILO"


def _through(rounded: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The rounded value going forward, the plain gradient going back."""
    return x + (rounded - x).detach()


class Weight(nn.Module):
    """A tensor whose rows (first dimension) each get their own step size."""

    def __init__(self, data: torch.Tensor, bits: int):
        super().__init__()
        self.raw = nn.Parameter(data)
        self.bits = bits
        self.rounding = False
        if bits == 4:  # learned; at 8 bits the largest value in the row sets it
            self.log_step = nn.Parameter(torch.zeros(len(data)))

    @torch.no_grad()
    def start_rounding(self) -> None:
        if self.bits == 4:
            self.log_step.copy_(_best_step(self.raw).log())
        self.rounding = True

    def steps(self) -> torch.Tensor:
        if self.bits == 4:
            s = self.log_step.exp()
        else:
            s = self.raw.detach().flatten(1).abs().amax(1) / 127
        s = s.clamp_min(1e-6)
        s = _through(s.half().float(), s)  # stored as float16
        return s.view(-1, *[1] * (self.raw.dim() - 1))

    def levels(self) -> tuple[int, int]:
        return (-8, 7) if self.bits == 4 else (-127, 127)

    def forward(self) -> torch.Tensor:
        if not self.rounding:
            return self.raw
        s = self.steps()
        x = (self.raw / s).clamp(*self.levels())
        return _through(x.round(), x) * s


def _best_step(w: torch.Tensor) -> torch.Tensor:
    """The step per row with the smallest squared rounding error at 4 bits."""
    w = w.flatten(1)
    top = w.abs().amax(1, keepdim=True).clamp_min(1e-5) / 7
    steps = top[None] * torch.linspace(0.3, 1.0, 36, device=w.device).view(-1, 1, 1)
    error = (((w / steps).round().clamp(-8, 7) * steps - w) ** 2).sum(2)
    return steps[:, :, 0].gather(0, error.argmin(0)[None])[0]


def weights(model: nn.Module) -> list[Weight]:
    return [m for m in model.modules() if isinstance(m, Weight)]


def start_rounding(model: nn.Module) -> None:
    for w in weights(model):
        w.start_rounding()


@torch.no_grad()
def pack(model: nn.Module, config: dict) -> bytes:
    """The model file. Turn rounding on first."""
    header = json.dumps(config, separators=(",", ":")).encode()
    out = [MAGIC, struct.pack("<I", len(header)), header]
    for w in weights(model):
        if not w.rounding:
            raise ValueError("turn rounding on before packing")
        s = w.steps()
        q = (w.raw / s).clamp(*w.levels()).round().to(torch.int8).cpu().numpy().ravel()
        out.append(s.cpu().numpy().ravel().astype("<f2").tobytes())
        if w.bits == 4:
            q = (np.append(q, 0) if len(q) % 2 else q).astype(np.uint8) & 15
            q = q[::2] | q[1::2] << 4
        out.append(q.tobytes())
    return b"".join(out)


def read_config(data: bytes) -> tuple[dict, int]:
    """The config and where the weights start."""
    if data[:4] != MAGIC:
        raise ValueError("not a kilochess model file")
    end = 8 + struct.unpack("<I", data[4:8])[0]
    return json.loads(data[8:end]), end


@torch.no_grad()
def unpack_into(model: nn.Module, data: bytes) -> None:
    """Fill a freshly built model with the values from a file."""
    at = read_config(data)[1]
    for w in weights(model):
        rows, n = len(w.raw), w.raw.numel()
        s = np.frombuffer(data, "<f2", rows, at).astype(np.float32)
        at += 2 * rows
        size = (n + 1) // 2 if w.bits == 4 else n
        q = np.frombuffer(data, np.uint8, size, at)
        at += size
        if w.bits == 4:
            q = np.stack([q & 15, q >> 4], 1).ravel()[:n].astype(np.int8)
            q = np.where(q > 7, q - 16, q)
        else:
            q = q.view(np.int8)
        values = q.reshape(rows, -1).astype(np.float32) * s[:, None]
        w.raw.copy_(torch.from_numpy(values).view_as(w.raw))
        w.rounding = False  # the values are already the rounded ones
    if at != len(data):
        raise ValueError("file does not match its config")
