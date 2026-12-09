"""Simple players for testing the evaluation tools."""

import random

import chess


def random_player(seed: int = 0):
    rng = random.Random(seed)

    def play(board: chess.Board) -> chess.Move:
        return rng.choice(list(board.legal_moves))

    return play


PLAYERS = {
    "random": random_player,
}
