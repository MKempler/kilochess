"""The model: one look at the board in, a score for every from-to move out.

A small transformer over the 64 squares. Each layer lets every square gather
information from the others. The layers can be run more than once (passes), which
adds rounds of thinking without adding bytes. Each pass has its own
normalization scales, everything else is shared.

Moves are from * 64 + to. Pawns reaching the last rank become queens; the model
never under-promotes.
"""

import os
import random
from dataclasses import asdict, dataclass

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from kilochess.encoding import NUM_SQUARE_TOKENS, encode_board, move_to_index
from kilochess.relations import NUM_RELATIONS, geometry, relations
from kilochess.rounding import Weight, pack, read_config, unpack_into


WINNING = 0.6  # winning chances from which avoid_repeats turns down a repetition
VARIED_MOVES = 4  # how many of its own first moves vary_opening picks at random
NEARLY = 1 / 3  # among the moves it likes at least this much as much as its favourite


@dataclass(frozen=True)
class Config:
    dim: int  # numbers per square
    layers: int  # stored layers
    passes: int  # times the board goes through them
    hidden: int  # width of the middle of each layer's feed-forward part
    head_dim: int = 8
    move_dim: int = 32
    value_dim: int = 2
    value_hidden: int = 32


def matrix(rows: int, cols: int, zero: bool = False, bits: int = 4) -> Weight:
    data = torch.zeros(rows, cols) if zero else (torch.rand(rows, cols) * 2 - 1) * cols**-0.5
    return Weight(data, bits)


class Norm(nn.Module):
    def __init__(self, dim: int, passes: int = 1):
        super().__init__()
        self.scale = Weight(torch.ones(passes, dim), 8)

    def forward(self, x: torch.Tensor, n: int = 0) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.scale()[n].to(x.dtype), 1e-5)


class Layer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.dim // cfg.head_dim
        self.heads, self.head_dim = h, cfg.head_dim
        self.norm1 = Norm(d, cfg.passes)
        self.qkv = matrix(3 * d, d)
        self.q_norm = Norm(cfg.head_dim, cfg.passes)
        self.k_norm = Norm(cfg.head_dim, cfg.passes)
        # attention bias for each (ranks, files) offset between two squares
        self.offsets = Weight(torch.zeros(h, 15 * 15), 8)
        # how much a square's query cares about each kind of link to another square
        self.links = Weight(torch.zeros(h, NUM_RELATIONS, cfg.head_dim), 8)
        self.out = matrix(d, d, zero=True)
        self.norm2 = Norm(d, cfg.passes)
        self.up = matrix(2 * cfg.hidden, d)
        self.down = matrix(d, cfg.hidden, zero=True)

    def forward(self, x, rel, offset_index, n: int):
        """rel: (batch, 64, relations, 64). n: which pass this is."""
        b, _, d = x.shape
        qkv = F.linear(self.norm1(x, n), self.qkv())
        q, k, v = qkv.view(b, 64, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q, n), self.k_norm(k, n)

        care = q @ self.links().to(q.dtype).transpose(1, 2)  # (batch, heads, 64, relations)
        bias = (care.transpose(1, 2) @ rel).transpose(1, 2) * self.head_dim**-0.5
        bias = bias + self.offsets()[:, offset_index].to(q.dtype)

        x = x + F.linear(
            F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, 64, d),
            self.out(),
        )
        gate, up = F.linear(self.norm2(x, n), self.up()).chunk(2, -1)
        return x + F.linear(F.silu(gate) * up, self.down())


class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.dim % cfg.head_dim:
            raise ValueError("dim must be a multiple of head_dim")
        self.cfg = cfg
        d = cfg.dim
        self.piece = Weight(torch.randn(NUM_SQUARE_TOKENS, d) * d**-0.5, 8)
        self.square = Weight(torch.randn(64, d) * 0.02, 8)
        self.castling = Weight(torch.randn(4, d) * 0.02, 8)
        self.ep = Weight(torch.randn(8, d) * 0.02, 8)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.norm = Norm(d)
        self.move_from = matrix(cfg.move_dim, d, bits=8)
        self.move_to = matrix(cfg.move_dim, d, bits=8)
        self.value1 = matrix(cfg.value_dim, d, bits=8)
        self.value2 = matrix(cfg.value_hidden, 64 * cfg.value_dim, bits=8)
        self.value3 = matrix(1, cfg.value_hidden, bits=8)

        for name, table in geometry().items():
            self.register_buffer(f"geo_{name}", table, persistent=False)
        self.geo_names = tuple(geometry())
        rank, file = torch.arange(64) // 8, torch.arange(64) % 8
        offset = (rank[None] - rank[:, None] + 7) * 15 + file[None] - file[:, None] + 7
        self.register_buffer("offset_index", offset, persistent=False)

    def forward(self, squares, castling, ep):
        """squares (batch, 64), castling (batch, 4) and ep (batch,) as in encoding.py.

        Returns move scores (batch, 4096) and the side to move's winning
        chances (batch,), both before softmax and sigmoid."""
        x = self.piece()[squares] + self.square()
        no_ep = torch.zeros_like(self.ep.raw[:1])
        x = x + (castling.float() @ self.castling() + torch.cat([self.ep(), no_ep])[ep])[:, None]

        cuda = x.device.type == "cuda"
        rel = relations(squares, {k: getattr(self, f"geo_{k}") for k in self.geo_names})
        rel = rel.transpose(1, 2).to(torch.bfloat16 if cuda else x.dtype)
        with torch.autocast(x.device.type, torch.bfloat16, enabled=cuda):
            for n in range(self.cfg.passes):
                for layer in self.layers:
                    x = layer(x, rel, self.offset_index, n)

        with torch.autocast(x.device.type, enabled=False):  # the heads need the precision
            x = self.norm(x.float())
            start, end = F.linear(x, self.move_from()), F.linear(x, self.move_to())
            moves = (start @ end.transpose(1, 2)).flatten(1) * self.cfg.move_dim**-0.5
            v = F.gelu(F.linear(x, self.value1())).flatten(1)
            v = F.linear(F.gelu(F.linear(v, self.value2())), self.value3())
        return moves, v[:, 0]


def save(model: Model, path: str) -> int:
    """Write the packed file and return its size in bytes."""
    data = pack(model, asdict(model.cfg))
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def load(path: str | os.PathLike, device: str = "cpu") -> Model:
    with open(path, "rb") as f:
        data = f.read()
    model = Model(Config(**read_config(data)[0]))
    unpack_into(model, data)
    return model.to(device).eval()


def _repeats(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    seen = board.is_repetition(2)
    board.pop()
    return seen


def _in_opening(board: chess.Board) -> bool:
    return board.fullmove_number <= VARIED_MOVES and board.root() == chess.Board()


@torch.no_grad()
def best_moves(
    model: Model,
    boards: list[chess.Board],
    batch: int = 1024,
    avoid_repeats: bool = False,
    vary_opening: random.Random | None = None,
) -> list[chess.Move]:
    """The legal move the model likes best on each board.

    The model only sees the current board, so it can repeat its way into a draw
    in a won game. With avoid_repeats, when it thinks it is winning, moves that
    bring back an earlier position of the game are skipped if there are others.
    The second time already counts, since the third can be the opponent's move.

    It also plays the same game every time if the opponent does. With vary_opening,
    its first moves in games from the normal start are drawn from its favourites, each
    as often as it likes them."""
    device = model.square.raw.device
    picked = []
    for at in range(0, len(boards), batch):
        part = boards[at : at + batch]
        squares, castling, ep = zip(*(encode_board(b) for b in part))
        scores, win = model(
            torch.from_numpy(np.stack(squares)).long().to(device),
            torch.from_numpy(np.stack(castling)).long().to(device),
            torch.tensor(ep, device=device),
        )
        chances = torch.sigmoid(win.float()).tolist()
        for board, row, chance in zip(part, scores.float().cpu().numpy(), chances):
            moves = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
            if avoid_repeats and chance > WINNING:
                moves = [m for m in moves if not _repeats(board, m)] or moves
            liked = row[[move_to_index(m, board.turn) for m in moves]]
            if vary_opening and _in_opening(board):
                share = np.exp(liked - liked.max())
                share[share < NEARLY] = 0
                picked.append(vary_opening.choices(moves, share.tolist())[0])
            else:
                picked.append(moves[int(liked.argmax())])
    return picked
