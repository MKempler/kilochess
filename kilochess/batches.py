"""Training batches from the shards that scripts/prepare_evals.py writes.

The target for a position mixes Stockfish's lines with the move preferences of
a stronger network (the teacher). The teacher's answers are worked out once and
kept next to each shard as a .teacher file with one LABEL per record.
"""

import glob
import os

import chess
import numpy as np
import torch

from kilochess.evals import RECORD, unpack_boards

TOP = 16
LABEL = np.dtype(
    [
        ("moves", "<u2", TOP),  # from * 64 + to, the teacher's favourites first
        ("probs", "<u2", TOP),  # 65535 = certain, 0 for unused places
        ("win", "<f4"),  # winning chances of the side to move
    ]
)

MAX_MOVES = 80  # positions with more legal moves are very rare and skipped
SPARE = 16  # extra records per batch, to make up for skipped ones

_BIT = np.uint64(1) << np.arange(64, dtype=np.uint64)
_ROOKS = (chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)


def win_chance(cp: np.ndarray) -> np.ndarray:
    """Lichess's formula, from centipawns to 0..1."""
    return 1 / (1 + np.exp(-0.00368208 * np.clip(cp.astype(np.float32), -20000, 20000)))


def legal_moves(squares: np.ndarray, castling: np.ndarray, ep: np.ndarray) -> list[list[int]]:
    """from * 64 + to for every legal move of each board, without under-promotions."""
    masks = [((squares == t) * _BIT).sum(1, dtype=np.uint64).tolist() for t in range(1, 13)]
    board = chess.Board(None)
    out = []
    for i in range(len(squares)):
        own, their = [m[i] for m in masks[:6]], [m[i] for m in masks[6:]]
        (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings) = (
            a | b for a, b in zip(own, their)
        )
        board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK] = sum(own), sum(their)
        board.occupied = sum(own) | sum(their)
        board.castling_rights = sum(r for k, r in enumerate(_ROOKS) if castling[i] >> k & 1)
        board.ep_square = None if ep[i] == 8 else chess.square(int(ep[i]), 5)
        out.append(
            [
                m.from_square * 64 + m.to_square
                for m in board.legal_moves
                if m.promotion in (None, chess.QUEEN)
            ]
        )
    return out


def make_batch(
    records: np.ndarray,
    labels: np.ndarray | None = None,
    teacher_share: float = 0.8,
    temperature: float = 0.02,
) -> dict[str, torch.Tensor]:
    """moves: legal moves per position, legal: which places are used, target: how
    much to want each one, win: winning chances. Positions we can't use are dropped."""
    n = len(records)
    squares = unpack_boards(records["board"])
    moves = np.zeros((n, MAX_MOVES), np.int64)
    legal = np.zeros((n, MAX_MOVES), bool)
    target = np.zeros((n, MAX_MOVES), np.float32)
    chances = win_chance(records["scores"])
    win = chances[:, 0].copy()
    keep = np.zeros(n, bool)

    for i, options in enumerate(legal_moves(squares, records["castling"], records["ep"])):
        if not 0 < len(options) <= MAX_MOVES:
            continue
        place = {m: j for j, m in enumerate(options)}
        # lines nearly as good as the best one share the target with it
        lines = [
            (place[m], c)
            for m, c in zip(records["moves"][i][: records["num_lines"][i]].tolist(), chances[i])
            if m in place
        ]
        if not lines:
            continue
        want = np.zeros(len(options), np.float32)
        best = max(c for _, c in lines)
        for j, c in lines:
            want[j] = np.exp((c - best) / temperature)
        want /= want.sum()
        if labels is not None:
            teacher = np.zeros(len(options), np.float32)
            for m, p in zip(labels["moves"][i].tolist(), labels["probs"][i].tolist()):
                if p:
                    teacher[place[m]] = p
            want = (1 - teacher_share) * want + teacher_share * teacher / teacher.sum()
            win[i] = (1 - teacher_share) * win[i] + teacher_share * labels["win"][i]
        keep[i] = True
        moves[i, : len(options)] = options
        legal[i, : len(options)] = True
        target[i, : len(options)] = want

    batch = {
        "squares": squares.astype(np.int64),
        "castling": (records["castling"][:, None] >> np.arange(4)) & 1,
        "ep": records["ep"].astype(np.int64),
        "moves": moves,
        "legal": legal,
        "target": target,
        "win": win,
    }
    return {k: torch.from_numpy(v[keep]) for k, v in batch.items()}


class Batches(torch.utils.data.IterableDataset):
    """Full batches from the shards in order (they are already shuffled). With
    several workers, each one takes every n-th batch. skip leaves out the first
    batches, to carry on with a run that had already used them."""

    def __init__(self, folder: str, size: int, teacher_share: float = 0.8, skip: int = 0):
        self.size, self.teacher_share, self.skip = size, teacher_share, skip
        self.shards = sorted(glob.glob(os.path.join(folder, "train-*.bin")))
        if not self.shards:
            raise FileNotFoundError(f"no shards in {folder}")

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        step, count = self.size + SPARE, 0
        for path in self.shards:
            records = np.memmap(path, RECORD, "r")
            labels = None
            if self.teacher_share:
                # a shard can be labelled only up to some point
                label_path = path.removesuffix(".bin") + ".teacher"
                if not os.path.exists(label_path):
                    return
                labels = np.memmap(label_path, LABEL, "r")
                records = records[: len(labels)]
            for at in range(0, len(records) - step + 1, step):
                # counted from the first one used, so the workers stay in order
                if count >= self.skip and (count - self.skip) % workers == worker:
                    part = slice(at, at + step)
                    batch = make_batch(
                        np.array(records[part]),
                        None if labels is None else np.array(labels[part]),
                        self.teacher_share,
                    )
                    if len(batch["win"]) >= self.size:
                        yield {k: v[: self.size] for k, v in batch.items()}
                count += 1
