"""Boards from the puzzles with the Python model's choice on each, so
web/check.mjs can test that web/kilochess.js picks the same moves.

  PYTHONPATH=. uv run python scripts/web_boards.py MODEL.kilo 1000 boards.json
  node web/check.mjs MODEL.kilo boards.json
"""

import json
import sys

import chess
import torch

from kilochess.encoding import encode_board, move_to_index
from kilochess.model import load
from kilochess.puzzles import load_puzzles

weights, count, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
model = load(weights)
rows = []
for puzzle in load_puzzles("data/puzzles.csv", count):
    board = chess.Board(puzzle.fen)
    board.push_uci(puzzle.moves[0])  # the opponent's move comes first
    squares, castling, ep = encode_board(board)
    legal = [
        move_to_index(m, board.turn)
        for m in board.legal_moves
        if m.promotion in (None, chess.QUEEN)
    ]
    with torch.no_grad():
        scores, win = model(
            torch.tensor(squares[None]).long(),
            torch.tensor(castling[None]).long(),
            torch.tensor([ep]),
        )
    scores = scores[0].double()
    top = sorted((scores[i].item() for i in legal), reverse=True)
    rows.append(
        {
            "squares": squares.tolist(),
            "castling": castling.tolist(),
            "ep": int(ep),
            "legal": legal,
            "best": max(legal, key=lambda i: scores[i].item()),
            "scores": [scores[i].item() for i in legal],
            "win": torch.sigmoid(win[0].double()).item(),
            "gap": top[0] - top[1] if len(top) > 1 else 99.0,  # how close the call was
        }
    )
with open(out, "w") as f:
    json.dump(rows, f)
