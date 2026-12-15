import io

import chess

from kilochess.players import greedy_player, random_player
from kilochess.uci import parse_position, serve


def run(commands: str, play) -> list[str]:
    out = io.StringIO()
    serve("test", play, io.StringIO(commands), out)
    return out.getvalue().splitlines()


def test_handshake():
    lines = run("uci\nisready\nquit\n", random_player())
    assert lines[-2:] == ["uciok", "readyok"]


def test_position_with_moves():
    board = parse_position("startpos moves e2e4 e7e5".split())
    assert board.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    fen = "7k/8/8/8/8/8/8/K6R w - - 0 1"
    board = parse_position(f"fen {fen} moves a1b1".split())
    assert board.turn == chess.BLACK and board.piece_at(chess.B1) is not None


def test_go_returns_legal_move():
    lines = run("position startpos moves e2e4\ngo movetime 100\nquit\n", random_player(seed=3))
    move = chess.Move.from_uci(lines[-1].split()[1])
    board = chess.Board()
    board.push_uci("e2e4")
    assert move in board.legal_moves


def test_greedy_takes_free_queen():
    # white rook can take an undefended queen
    board = chess.Board("k7/8/8/3q4/8/8/8/K2R4 w - - 0 1")
    assert greedy_player()(board) == chess.Move.from_uci("d1d5")


def test_greedy_avoids_losing_its_queen():
    # Qxa7 wins a pawn but the king recaptures the queen
    board = chess.Board("1k6/p7/8/8/8/8/8/Q5K1 w - - 0 1")
    assert greedy_player()(board) != chess.Move.from_uci("a1a7")


def test_greedy_plays_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert greedy_player()(board) == chess.Move.from_uci("a1a8")
