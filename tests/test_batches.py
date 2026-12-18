import random

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kilochess.batches import LABEL, Batches, legal_moves, make_batch  # noqa: E402
from kilochess.encoding import encode_board, move_to_index  # noqa: E402
from kilochess.evals import RECORD, pack_board  # noqa: E402


def random_boards(n, seed=0):
    rng = random.Random(seed)
    board, out = chess.Board(), []
    while len(out) < n:
        if board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            out.append(board.copy())
    return out


def options(board):
    return [
        move_to_index(m, board.turn)
        for m in board.legal_moves
        if m.promotion in (None, chess.QUEEN)
    ]


def make_records(boards, lines):
    """lines: per board a list of (move index, centipawns), best first"""
    records = np.zeros(len(boards), RECORD)
    for r, board, ls in zip(records, boards, lines):
        squares, castling, ep = encode_board(board)
        r["board"] = np.frombuffer(pack_board(squares.tobytes()), np.uint8)
        r["castling"], r["ep"], r["num_lines"] = castling @ [1, 2, 4, 8], ep, len(ls)
        for k, (move, cp) in enumerate(ls):
            r["moves"][k], r["scores"][k] = move, cp
    return records


SPECIAL = [
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
    "3rk3/4P3/8/8/8/8/8/4K3 w - - 0 1",
]


def test_legal_moves_match_python_chess():
    boards = random_boards(1500) + [chess.Board(f) for f in SPECIAL]
    records = make_records(boards, [[(0, 0)]] * len(boards))
    squares = np.stack([encode_board(b)[0] for b in boards])
    got = legal_moves(squares, records["castling"], records["ep"])
    for board, g in zip(boards, got):
        assert sorted(g) == sorted(options(board)), board.fen()


def test_stockfish_target():
    board = chess.Board()
    e4, d4, a4 = (move_to_index(chess.Move.from_uci(u), chess.WHITE) for u in ("e2e4", "d2d4", "a2a4"))
    b = make_batch(make_records([board], [[(e4, 40), (d4, 40), (a4, -300)]]))
    got = dict(zip(b["moves"][0].tolist(), b["target"][0].tolist()))
    assert got[e4] == pytest.approx(0.5, abs=1e-3) and got[d4] == pytest.approx(0.5, abs=1e-3)
    assert got[a4] < 1e-3
    assert b["target"][0].sum().item() == pytest.approx(1)
    assert b["win"][0].item() == pytest.approx(0.537, abs=0.001)


def test_teacher_is_mixed_in():
    board = chess.Board()
    e4, d4 = (move_to_index(chess.Move.from_uci(u), chess.WHITE) for u in ("e2e4", "d2d4"))
    labels = np.zeros(1, LABEL)
    labels["moves"][0, :2], labels["probs"][0, :2], labels["win"] = (d4, e4), (49151, 16384), 1.0
    b = make_batch(make_records([board], [[(e4, 0)]]), labels, teacher_share=0.8)
    got = dict(zip(b["moves"][0].tolist(), b["target"][0].tolist()))
    assert got[e4] == pytest.approx(0.2 + 0.8 * 0.25, abs=1e-3)
    assert got[d4] == pytest.approx(0.8 * 0.75, abs=1e-3)
    assert b["win"][0].item() == pytest.approx(0.9)


def test_drops_positions_without_a_usable_move():
    boards = random_boards(3)
    lines = [[(options(b)[0], 0)] for b in boards]
    lines[1] = [(0, 0)]  # a1a1
    b = make_batch(make_records(boards, lines))
    assert len(b["win"]) == 2
    assert torch.equal(b["squares"][1], torch.from_numpy(encode_board(boards[2])[0]).long())


def test_workers_share_the_shards(tmp_path):
    boards = random_boards(200)
    records = make_records(boards, [[(options(b)[0], i)] for i, b in enumerate(boards)])
    for k in range(2):
        records[k * 100 : (k + 1) * 100].tofile(tmp_path / f"train-{k:03d}.bin")
    stream = Batches(str(tmp_path), 8, teacher_share=0)
    alone = sorted(b["win"][0].item() for b in stream)
    shared = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=2)
    assert len(alone) == 8
    assert sorted(b["win"][0].item() for b in shared) == alone


def test_stops_where_the_teacher_stopped(tmp_path):
    boards = random_boards(100)
    records = make_records(boards, [[(options(b)[0], 0)] for b in boards])
    records.tofile(tmp_path / "train-000.bin")
    labels = np.zeros(50, LABEL)
    labels["moves"][:, 0], labels["probs"][:, 0] = records["moves"][:50, 0], 65535
    labels.tofile(tmp_path / "train-000.teacher")
    assert len(list(Batches(str(tmp_path), 8))) == 2


def test_skip_carries_on_in_the_same_order(tmp_path):
    boards = random_boards(240)
    records = make_records(boards, [[(options(b)[0], i)] for i, b in enumerate(boards)])
    records.tofile(tmp_path / "train-000.bin")

    def seen(skip, workers):
        stream = Batches(str(tmp_path), 8, teacher_share=0, skip=skip)
        loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers)
        return [b["win"][0].item() for b in loader]

    everything = seen(0, 0)
    assert len(everything) == 10
    assert seen(3, 0) == seen(3, 2) == everything[3:]


def test_the_second_trip_has_the_same_positions_in_other_batches(tmp_path):
    boards = random_boards(480)
    records = make_records(boards, [[(options(b)[0], i)] for i, b in enumerate(boards)])
    for k in range(4):
        records[k * 120 : (k + 1) * 120].tofile(tmp_path / f"train-{k:03d}.bin")

    def seen(skip=0, workers=0, trips=2):
        stream = Batches(str(tmp_path), 8, teacher_share=0, skip=skip, trips=trips)
        loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers)
        return [tuple(b["win"].tolist()) for b in loader]

    both = seen()
    first, second = both[:20], both[20:]
    assert first == seen(trips=1)
    # starting half a batch in costs one batch per shard
    assert len(second) == 16 == Batches(str(tmp_path), 8, 0, trips=2).available() - 20
    assert not set(first) & set(second)
    shards = [int(np.searchsorted(sorted(win for b in first for win in b), b[0]) // 40) for b in second]
    assert sorted(set(shards)) == [0, 1, 2, 3] and shards != sorted(shards)
    # carrying on in the first trip, where the second starts, and inside it
    for skip in (7, 20, 29):
        assert seen(skip) == seen(skip, workers=3) == both[skip:]
