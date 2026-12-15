import random

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kilochess.encoding import encode_board, orient  # noqa: E402
from kilochess.relations import NAMES, geometry, relations  # noqa: E402


def random_boards(n, seed=0):
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(n):
        if board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        yield board.copy()


def all_relations(boards):
    squares = torch.from_numpy(np.stack([encode_board(b)[0] for b in boards])).long()
    return dict(zip(NAMES, relations(squares, geometry()).unbind(1)))


def test_attacks_match_python_chess():
    boards = list(random_boards(400))
    got = all_relations(boards)["attacks"]
    for board, g in zip(boards, got):
        b = orient(board)
        want = [[j in b.attacks(i) for j in range(64)] for i in range(64)]
        assert g.tolist() == want, board.fen()


def test_attacked_by_is_the_reverse():
    r = all_relations(list(random_boards(50)))
    assert torch.equal(r["attacked_by"], r["attacks"].transpose(1, 2))


def test_lines_and_blockers_match_python_chess():
    boards = list(random_boards(60, seed=1))
    r = all_relations(boards)
    for n, board in enumerate(boards):
        b = orient(board)
        for i in range(64):
            for j in range(64):
                if i == j:
                    kind = None
                elif chess.square_rank(i) == chess.square_rank(j) or chess.square_file(
                    i
                ) == chess.square_file(j):
                    kind = "line"
                elif chess.square_distance(i, j) == abs(
                    chess.square_rank(i) - chess.square_rank(j)
                ) == abs(chess.square_file(i) - chess.square_file(j)):
                    kind = "diagonal"
                else:
                    kind = None
                blockers = [b.color_at(s) for s in chess.SquareSet.between(i, j) if b.piece_at(s)]
                for k in ("line", "diagonal"):
                    assert r[k][n, i, j] == (kind == k and not blockers)
                    assert r[f"{k}_own"][n, i, j] == (kind == k and blockers == [chess.WHITE])
                    assert r[f"{k}_their"][n, i, j] == (kind == k and blockers == [chess.BLACK])
