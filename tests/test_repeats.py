from types import SimpleNamespace

import chess
import pytest

torch = pytest.importorskip("torch")

from kilochess.encoding import move_to_index  # noqa: E402
from kilochess.model import best_moves  # noqa: E402


class Fake:
    """Likes the given moves in order, and thinks it wins with the given chance."""

    square = SimpleNamespace(raw=torch.zeros(1))

    def __init__(self, turn, likes, chance):
        self.scores = torch.zeros(1, 4096)
        for i, uci in enumerate(likes):
            self.scores[0, move_to_index(chess.Move.from_uci(uci), turn)] = 10 - i
        self.win = torch.logit(torch.tensor([chance]))

    def __call__(self, squares, castling, ep):
        return self.scores, self.win


def after(moves, fen=chess.STARTING_FEN):
    board = chess.Board(fen)
    for uci in moves.split():
        board.push_uci(uci)
    return board


def pick(board, likes, chance, avoid_repeats=True):
    model = Fake(board.turn, likes, chance)
    return best_moves(model, [board], avoid_repeats=avoid_repeats)[0].uci()


SHUFFLE = "g1f3 g8f6 f3g1 f6g8"  # back at the start, and g1f3 repeats too


def test_winning_side_does_not_repeat():
    board = after(SHUFFLE)
    assert pick(board, ["g1f3", "e2e4"], 0.9) == "e2e4"
    assert board.fen() == after(SHUFFLE).fen() and len(board.move_stack) == 4


@pytest.mark.parametrize("chance", [0.1, 0.5, 0.55])
def test_otherwise_it_may_repeat(chance):
    assert pick(after(SHUFFLE), ["g1f3", "e2e4"], chance) == "g1f3"


def test_off_by_default():
    board = after(SHUFFLE)
    assert best_moves(Fake(board.turn, ["g1f3", "e2e4"], 0.9), [board])[0].uci() == "g1f3"


def test_new_positions_are_left_alone():
    assert pick(after("g1f3 g8f6"), ["f3e5", "e2e4"], 0.9) == "f3e5"


def test_black_too():
    board = after("e2e4 g8f6 b1c3 f6g8 c3b1")  # g8f6 was already played here
    assert pick(board, ["g8f6", "e7e5"], 0.9) == "e7e5"


def test_plays_on_when_every_move_repeats():
    # the white king can only go between a1 and a2
    board = after("a1a2 h8g8 a2a1 g8h8", "1r5k/8/8/8/8/7r/8/K7 w - - 0 1")
    assert [m.uci() for m in board.legal_moves] == ["a1a2"]
    assert pick(board, ["a1a2"], 0.9) == "a1a2"


def test_steps_in_before_the_opponent_can_make_it_three():
    """White always wants to shuffle its knight and black always plays along.
    Without the rule black's move completes the third repeat."""
    for avoid_repeats, drawn in ((False, True), (True, False)):
        board = chess.Board()
        for _ in range(4):
            likes = ["f3g1", "g1f3", "e2e4", "d2d4"]
            board.push_uci(pick(board, likes, 0.9, avoid_repeats))
            back = chess.Move.from_uci("f6g8")
            board.push(back if back in board.legal_moves else chess.Move.from_uci("g8f6"))
        assert board.is_repetition(3) == drawn
