import shutil

import chess
import pytest

from kilochess.players import random_player, stockfish_player


def test_random_player_plays_legal_moves():
    play = random_player(seed=1)
    board = chess.Board()
    for _ in range(40):
        if board.is_game_over():
            break
        move = play(board)
        assert move in board.legal_moves
        board.push(move)


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="stockfish not installed")
def test_stockfish_finds_mate_in_one():
    play = stockfish_player(movetime_ms=50)
    board = chess.Board("7k/p4ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    board.push(play(board))
    assert board.is_checkmate()


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="stockfish not installed")
def test_stockfish_sees_moves_played_so_far():
    # position sent as start + moves, so the engine gets the game history
    play = stockfish_player(movetime_ms=20)
    board = chess.Board()
    for san in ("e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6"):
        board.push_san(san)
    assert play(board) == board.parse_san("Qxf7#")
