import math
import random
from collections import Counter

import chess
import pytest

torch = pytest.importorskip("torch")

from kilochess.model import best_moves  # noqa: E402
from test_repeats import Fake, after  # noqa: E402


def picks(board, likes, scores, times=600):
    model = Fake(board.turn, likes, 0.5)
    for i, s in enumerate(scores):
        model.scores[model.scores == 10 - i] = 100 + math.log(s)
    rng = random.Random(0)
    return Counter(best_moves(model, [board], vary_opening=rng)[0].uci() for _ in range(times))


LIKES, SCORES = ["e2e4", "d2d4", "a2a3"], [0.6, 0.3, 0.1]  # a2a3 is liked too little


def test_first_moves_are_drawn_from_the_favourites():
    seen = picks(chess.Board(), LIKES, SCORES)
    assert set(seen) == {"e2e4", "d2d4"}
    assert seen["e2e4"] / seen["d2d4"] == pytest.approx(2, rel=0.25)


def test_black_varies_too():
    seen = picks(after("e2e4"), ["e7e5", "c7c5"], [0.5, 0.4])
    assert set(seen) == {"e7e5", "c7c5"}


def test_a_move_liked_a_quarter_as_much_still_gets_played():
    assert set(picks(chess.Board(), LIKES, [0.6, 0.15, 0.1])) == {"e2e4", "d2d4"}


def test_only_the_first_six_moves_vary():
    five = "g1f3 g8f6 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 e1g1 e8g8"
    assert len(picks(after(five), LIKES, SCORES)) == 2
    assert set(picks(after(five + " a1b1 a8b8"), LIKES, SCORES)) == {"e2e4"}


def test_other_starting_positions_are_left_alone():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w Qkq - 0 1")
    assert set(picks(board, LIKES, SCORES)) == {"e2e4"}


def test_without_it_the_favourite_is_always_played():
    model = Fake(chess.WHITE, LIKES, 0.5)
    assert {best_moves(model, [chess.Board()])[0].uci() for _ in range(20)} == {"e2e4"}
