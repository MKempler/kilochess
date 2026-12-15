"""Training positions from the Lichess evaluation database.

https://database.lichess.org/#evals: one JSON position per line, with one or
more Stockfish analyses of up to a few dozen lines each.

Two things to watch in that file:
  - scores are from white's side, also when black is to move
  - castling is written king-takes-rook (e1h1), not e1g1

Each position becomes one fixed-size record, seen from the side to move like
everywhere else (see encoding.py).
"""

import hashlib
import json

import chess
import numpy as np

from kilochess.encoding import NO_EP, move_to_index

MAX_LINES = 5
MATE = 30000  # mate in n is stored as MATE - n, getting mated in n as n - MATE
MAX_CP = 20000

RECORD = np.dtype(
    [
        ("board", "u1", 32),  # two squares per byte, a1 in the low half of byte 0
        ("castling", "u1"),  # bits: own K, own Q, their K, their Q
        ("ep", "u1"),  # file 0-7, or 8 for none
        ("num_lines", "u1"),
        ("depth", "u1"),
        ("moves", "<u2", MAX_LINES),  # best first, the rest 0
        ("scores", "<i2", MAX_LINES),  # centipawns for the side to move
        ("best", "<u2"),  # first choice of the deepest analysis
    ]
)

_WHITE_TOKENS = {c: i + 1 for i, c in enumerate("PNBRQKpnbrqk")}
_BLACK_TOKENS = {c: i + 1 for i, c in enumerate("pnbrqkPNBRQK")}


def parse_board(placement: str, white: bool) -> bytes:
    """64 square tokens from the first FEN field, same as encode_board."""
    tokens = _WHITE_TOKENS if white else _BLACK_TOKENS
    ranks = placement.split("/")
    out = bytearray()
    for rank in reversed(ranks) if white else ranks:
        for c in rank:
            if c.isdigit():
                out.extend(bytes(int(c)))
            else:
                out.append(tokens[c])
    if len(out) != 64:
        raise ValueError(f"bad board: {placement}")
    return bytes(out)


def pack_board(squares: bytes) -> bytes:
    return bytes(squares[i] | squares[i + 1] << 4 for i in range(0, 64, 2))


def unpack_boards(packed: np.ndarray) -> np.ndarray:
    """(..., 32) packed bytes back to (..., 64) square tokens."""
    return np.stack([packed & 15, packed >> 4], axis=-1).reshape(*packed.shape[:-1], 64)


def board_key(packed: bytes) -> int:
    """Stable 64-bit id of a board, ignoring castling and en passant. Used to
    drop puzzle positions and to split off validation data."""
    return int.from_bytes(hashlib.blake2b(packed, digest_size=8).digest(), "little")


def _castling_bits(rights: str, white: bool) -> int:
    order = "KQkq" if white else "kqKQ"
    return sum(1 << i for i, c in enumerate(order) if c in rights)


def _standard_castling(bits: int, squares: bytes) -> bool:
    """False when a castling right has no king and rook on their usual squares.
    The database has some chess960 positions, which we don't train on."""
    needs = ((chess.E1, 6, chess.H1, 4), (chess.E1, 6, chess.A1, 4),
             (chess.E8, 12, chess.H8, 10), (chess.E8, 12, chess.A8, 10))  # fmt: skip
    return all(
        squares[k_sq] == k and squares[r_sq] == r
        for i, (k_sq, k, r_sq, r) in enumerate(needs)
        if bits >> i & 1
    )


def _move_index(uci: str, squares: bytes, white: bool) -> int:
    move = chess.Move.from_uci(uci)
    flip = 0 if white else 56
    start, end = move.from_square ^ flip, move.to_square ^ flip
    if squares[start] == 6 and squares[end] == 4:  # own king takes own rook
        end = chess.G1 if end > start else chess.C1
    return move_to_index(chess.Move(start, end, move.promotion), chess.WHITE)


def _score(pv: dict, white: bool) -> int:
    if "mate" in pv:
        n = pv["mate"]
        value = MATE - n if n > 0 else -MATE - n
    else:
        value = max(-MAX_CP, min(MAX_CP, pv["cp"]))
    return value if white else -value


def convert(line: str | bytes) -> tuple[int, tuple] | None:
    """One line of the database to (board_key, fields of a RECORD), or None for
    a chess960 position."""
    entry = json.loads(line)
    placement, turn, rights, ep = entry["fen"].split()[:4]
    white = turn == "w"
    squares = parse_board(placement, white)
    castling = _castling_bits(rights, white)
    if not _standard_castling(castling, squares):
        return None
    packed = pack_board(squares)

    ep_file = NO_EP
    if ep != "-" and chess.Board(f"{placement} {turn} {rights} {ep} 0 1").has_legal_en_passant():
        ep_file = ord(ep[0]) - ord("a")

    # the analysis with the most lines gives the training target, deepest first
    # when tied. A single-line analysis is often deeper, so keep its move too.
    evals = entry["evals"]
    widest = max(evals, key=lambda e: (min(len(e["pvs"]), MAX_LINES), e["depth"]))
    deepest = max(evals, key=lambda e: (e["depth"], e["knodes"]))

    def first_move(pv: dict) -> int:
        return _move_index(pv["line"].split(" ", 1)[0], squares, white)

    pvs = widest["pvs"][:MAX_LINES]
    pad = [0] * (MAX_LINES - len(pvs))
    return board_key(packed), (
        np.frombuffer(packed, dtype=np.uint8),
        castling,
        ep_file,
        len(pvs),
        min(widest["depth"], 255),
        [first_move(pv) for pv in pvs] + pad,
        [_score(pv, white) for pv in pvs] + pad,
        first_move(deepest["pvs"][0]),
    )


def puzzle_keys(puzzles) -> set[int]:
    """Keys of every position that comes up in the given puzzles."""
    keys = set()
    for puzzle in puzzles:
        board = chess.Board(puzzle.fen)
        for uci in (None, *puzzle.moves):
            if uci:
                board.push_uci(uci)
            squares = parse_board(board.board_fen(), board.turn)
            keys.add(board_key(pack_board(squares)))
    return keys
