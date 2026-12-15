import json
import random

import chess
import numpy as np
import pytest

from kilochess.encoding import encode_board, index_to_move
from kilochess.evals import (
    MATE,
    RECORD,
    board_key,
    convert,
    pack_board,
    parse_board,
    puzzle_keys,
    unpack_boards,
)
from kilochess.puzzles import Puzzle


def entry(fen, *evals):
    """evals: (depth, [(move, score dict), ...])"""
    return json.dumps(
        {
            "fen": fen,
            "evals": [
                {"depth": d, "knodes": 1, "pvs": [{**s, "line": f"{m} a1a2"} for m, s in pvs]}
                for d, pvs in evals
            ],
        }
    )


def record(line):
    return np.array([convert(line)[1]], dtype=RECORD)[0]


def random_boards(n, seed=0):
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(n):
        if board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        yield board.copy()


def test_matches_encode_board():
    for board in random_boards(1500):
        move = next(iter(board.legal_moves), None)
        if move is None:
            continue
        fen = " ".join(board.fen(en_passant="fen").split()[:4])
        r = record(entry(fen, (10, [(board.uci(move, chess960=True), {"cp": 5})])))
        squares, castling, ep = encode_board(board)
        assert (unpack_boards(r["board"]) == squares).all()
        assert [r["castling"] >> i & 1 for i in range(4)] == list(castling)
        assert r["ep"] == ep


def test_every_legal_move_round_trips():
    # includes castling, which the database writes as king takes rook
    castled = promoted = 0
    boards = list(random_boards(1500, seed=1))
    boards += [chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"), chess.Board("r3k2r/1P6/8/8/8/8/8/R3K2R w KQkq - 0 1")]
    for board in boards:
        fen = " ".join(board.fen().split()[:4])
        for move in board.legal_moves:
            r = record(entry(fen, (10, [(board.uci(move, chess960=True), {"cp": 0})])))
            assert index_to_move(int(r["moves"][0]), board) == move
            castled += board.is_castling(move)
            promoted += move.promotion is not None
    assert castled >= 4 and promoted >= 8


@pytest.mark.parametrize("turn, sign", [("w", 1), ("b", -1)])
def test_scores_are_for_the_side_to_move(turn, sign):
    fen = f"4k3/8/8/8/8/8/8/4K3 {turn} - -"
    m = "e1e2" if turn == "w" else "e8e7"
    r = record(entry(fen, (10, [(m, {"cp": 70}), (m, {"mate": 3}), (m, {"mate": -2})])))
    assert list(r["scores"][:3]) == [70 * sign, (MATE - 3) * sign, (2 - MATE) * sign]
    assert r["num_lines"] == 3


def test_most_lines_wins_and_deepest_move_is_kept():
    fen = "4k3/8/8/8/8/8/8/4K3 w - -"
    r = record(
        entry(
            fen,
            (50, [("e1d1", {"cp": 1})]),
            (20, [("e1e2", {"cp": 3}), ("e1f1", {"cp": 2})]),
            (30, [("e1f2", {"cp": 3}), ("e1f1", {"cp": 2})]),
        )
    )
    board = chess.Board(fen + " 0 1")
    assert index_to_move(int(r["moves"][0]), board).uci() == "e1f2"
    assert index_to_move(int(r["best"]), board).uci() == "e1d1"
    assert r["depth"] == 30


def test_chess960_positions_are_dropped():
    # real line from the database: castling rights with the king on f8
    fen = "bnqnrkrb/pppppp1p/6p1/8/3P4/4P3/PPP2PPP/BNQNRKRB b KQkq -"
    assert convert(entry(fen, (10, [("b7b5", {"cp": 0})]))) is None


def test_puzzle_keys_cover_every_position_and_its_mirror():
    puzzle = Puzzle("x", 1000, chess.STARTING_FEN, ("e2e4", "e7e5"))
    keys = puzzle_keys([puzzle])
    assert len(keys) == 3
    board = chess.Board()
    board.push_uci("e2e4")
    for b in (board, board.mirror()):
        assert board_key(pack_board(parse_board(b.board_fen(), b.turn))) in keys
