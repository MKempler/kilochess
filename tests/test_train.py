import random

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kilochess import players  # noqa: E402
from kilochess.batches import LABEL  # noqa: E402
from kilochess.train import parser, speed_at, train  # noqa: E402
from test_batches import make_records, options, random_boards  # noqa: E402


def test_learning_rate_schedule():
    assert speed_at(50, 1000, 100) == 0.5
    assert speed_at(700, 1000, 100) == 1
    assert speed_at(875, 1000, 100) == 0.5
    assert speed_at(1000, 1000, 100) == 0


def test_short_run_learns_and_writes_a_model_that_plays(tmp_path):
    # "Stockfish" and the teacher both want the move from the furthest square up the board
    boards = random_boards(6500)
    random.Random(0).shuffle(boards)
    records = make_records(boards, [[(max(options(b)), 50)] for b in boards])
    records[:6000].tofile(tmp_path / "train-000.bin")
    records[6000:].tofile(tmp_path / "val.bin")
    labels = np.zeros(6000, LABEL)
    labels["moves"][:, 0], labels["probs"][:, 0] = records["moves"][:6000, 0], 65535
    labels["win"] = 0.5
    labels.tofile(tmp_path / "train-000.teacher")

    args = f"""--name t --data {tmp_path} --out {tmp_path} --dim 16 --layers 1 --passes 2 --hidden 16
        --positions 3800 --batch 32 --workers 0 --device cpu --no-compile"""
    result = train(parser().parse_args([*args.split(), "--puzzles", ""]))

    guessing = np.mean([np.log(len(options(b))) for b in boards[6000:]])
    assert result["val_loss"] < 0.7 * guessing
    assert result["bytes"] == (tmp_path / "t.kilo").stat().st_size
    board = chess.Board()
    assert players.net_player(tmp_path / "t.kilo")(board) in board.legal_moves
