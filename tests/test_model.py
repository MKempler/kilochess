import random

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kilochess.encoding import encode_board  # noqa: E402
from kilochess.model import Config, Model, load, save  # noqa: E402
from kilochess.rounding import start_rounding, weights  # noqa: E402

LOOPED = Config(dim=80, layers=7, passes=2, hidden=136)
PLAIN = Config(dim=56, layers=14, passes=1, hidden=92)
SMALL = Config(dim=16, layers=2, passes=2, hidden=24)


def inputs(n=24, seed=0):
    rng = random.Random(seed)
    board, out = chess.Board(), []
    while len(out) < n:
        if board.is_game_over():
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        out.append(encode_board(board))
    squares, castling, ep = zip(*out)
    return (
        torch.from_numpy(np.stack(squares)).long(),
        torch.from_numpy(np.stack(castling)).long(),
        torch.tensor(ep),
    )


def scrambled(cfg, seed=0):
    """A model with no zero weights left, so every part matters."""
    torch.manual_seed(seed)
    model = Model(cfg)
    with torch.no_grad():
        for w in weights(model):
            w.raw.add_(torch.randn_like(w.raw) * 0.05)
    return model


@pytest.mark.parametrize("cfg", [LOOPED, PLAIN])
def test_trial_models_fit_in_256_kb(cfg, tmp_path):
    model = Model(cfg)
    start_rounding(model)
    size = save(model, tmp_path / "m.kilo")
    assert size == (tmp_path / "m.kilo").stat().st_size
    assert 250_000 < size <= 256_000


def test_file_plays_exactly_like_the_rounded_model(tmp_path):
    model = scrambled(LOOPED)
    start_rounding(model)
    save(model, tmp_path / "m.kilo")
    again = load(tmp_path / "m.kilo")
    with torch.no_grad():
        for a, b in zip(model(*inputs()), again(*inputs())):
            assert torch.allclose(a, b, atol=1e-4)
    for a, b in zip(weights(model), weights(again)):
        assert torch.allclose(a(), b(), atol=1e-6)


def test_rounded_weights_use_at_most_16_levels():
    model = scrambled(SMALL)
    start_rounding(model)
    for w in weights(model):
        for row in (w() / w.steps()).flatten(1):
            assert len(row.round().unique()) <= (16 if w.bits == 4 else 255)


@pytest.mark.parametrize("rounding", [False, True])
def test_every_weight_learns(rounding):
    model = scrambled(SMALL)
    if rounding:
        start_rounding(model)
    squares, castling, _ = inputs()
    moves, value = model(squares, castling, torch.arange(len(squares)) % 9)
    (moves.logsumexp(1).mean() + value.square().mean()).backward()
    for name, p in model.named_parameters():
        if name.endswith("log_step") and not rounding:
            continue
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_second_pass_has_its_own_scales():
    model = scrambled(SMALL)
    before = model(*inputs())[0]
    with torch.no_grad():
        model.layers[0].norm1.scale.raw[1] *= 2
    assert not torch.allclose(before, model(*inputs())[0])


def test_sees_castling_and_en_passant():
    model = scrambled(SMALL)
    squares, castling, ep = inputs(1)
    base = model(squares, castling, ep)[0]
    assert not torch.allclose(base, model(squares, 1 - castling, ep)[0])
    assert not torch.allclose(base, model(squares, castling, (ep + 1) % 9)[0])
