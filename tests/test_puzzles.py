import os

import chess
import pytest

from kilochess.puzzles import Puzzle, load_puzzles, solve, solve_together, wilson

DATA = "data/puzzles.csv"

# opponent plays Qxe7?? and black mates: Bg2+ Ke1 Nhf3#  (puzzle 00Pbs)
MATE = Puzzle(
    "00Pbs",
    2106,
    "3r1rk1/Q3qppp/8/1ppb4/2Pn1B1n/2N3P1/PP3P2/R2R1K2 w - - 0 21",
    ("a7e7", "d5g2", "f1e1", "h4f3"),
)


def scripted(*ucis):
    """A player that plays the given moves in order."""
    moves = iter(ucis)
    return lambda board: chess.Move.from_uci(next(moves))


def test_solution_is_solved():
    r = solve(MATE, scripted("d5g2", "h4f3"))
    assert r.strict and r.lenient


def test_wrong_first_move_fails():
    r = solve(MATE, scripted("f8e8"))  # legal, but not the solution
    assert not r.strict and not r.lenient


def test_other_mate_counts_only_when_lenient():
    # after ...a6, white has two back-rank mates: Rd8# (solution) and Re8#
    p = Puzzle("x", 1000, "7k/p4ppp/8/8/8/8/5PPP/3RR1K1 b - - 0 1", ("a7a6", "d1d8"))
    r = solve(p, scripted("e1e8"))
    assert not r.strict and r.lenient


def test_illegal_move_raises():
    with pytest.raises(ValueError):
        solve(MATE, scripted("a1a8"))


def test_wilson():
    lo, hi = wilson(7500, 10000)
    assert hi - lo == pytest.approx(0.017, abs=0.001)  # about +/- 0.85 points
    assert wilson(0, 10)[0] == 0.0
    lo, hi = wilson(3, 10)
    lo2, hi2 = wilson(7, 10)
    assert lo == pytest.approx(1 - hi2) and hi == pytest.approx(1 - lo2)


@pytest.mark.skipif(not os.path.exists(DATA), reason="puzzles.csv not downloaded")
def test_benchmark_file():
    puzzles = load_puzzles(DATA)
    assert len(puzzles) == 10_000
    assert all(len(p.moves) % 2 == 0 for p in puzzles)
    # replaying the solution must be legal and solve every puzzle
    for p in puzzles[:500]:
        solver_moves = iter(p.moves[1::2])
        r = solve(p, lambda b: chess.Move.from_uci(next(solver_moves)))
        assert r.strict, p.puzzle_id


def test_solving_together_gives_the_same_results():
    if not os.path.exists(DATA):
        pytest.skip("puzzles.csv not downloaded")
    puzzles = load_puzzles(DATA, 400)
    solution = {}
    for p in puzzles:
        board = chess.Board(p.fen)
        for i, uci in enumerate(p.moves):
            if i % 2:
                solution[board.fen()] = chess.Move.from_uci(uci)
            board.push_uci(uci)

    def player(board):  # right about five times out of six
        fen = board.fen()
        return next(iter(board.legal_moves)) if sum(map(ord, fen)) % 6 == 0 else solution[fen]

    together = solve_together(puzzles, lambda boards: [player(b) for b in boards])
    assert together == [solve(p, player) for p in puzzles]
    assert 0 < sum(r.strict for r in together) < len(puzzles)
