import json
import random

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import kilochess.train as training  # noqa: E402
from kilochess import players  # noqa: E402
from kilochess.batches import LABEL, make_batch  # noqa: E402
from kilochess.model import Config, Model  # noqa: E402
from kilochess.train import parser, speed_at, train  # noqa: E402
from test_batches import make_records, options, random_boards  # noqa: E402


def test_learning_rate_schedule():
    assert speed_at(50, 1000, 100) == 0.5
    assert speed_at(700, 1000, 100) == 1
    assert speed_at(875, 1000, 100) == 0.5
    assert speed_at(1000, 1000, 100) == 0


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A data folder and its boards. "Stockfish" and the teacher both want the move
    from the furthest square up the board."""
    folder = tmp_path_factory.mktemp("data")
    boards = random_boards(6500)
    random.Random(0).shuffle(boards)
    records = make_records(boards, [[(max(options(b)), 50)] for b in boards])
    records[:6000].tofile(folder / "train-000.bin")
    records[6000:].tofile(folder / "val.bin")
    labels = np.zeros(6000, LABEL)
    labels["moves"][:, 0], labels["probs"][:, 0] = records["moves"][:6000, 0], 65535
    labels["win"] = 0.5
    labels.tofile(folder / "train-000.teacher")
    return folder, boards


def small_run(data, out, *more, positions=3800):
    args = f"""--name t --data {data[0]} --out {out} --dim 16 --layers 1 --passes 2 --hidden 16
        --positions {positions} --batch 32 --workers 0 --device cpu --no-compile"""
    return train(parser().parse_args([*args.split(), "--puzzles", "", *more]))


def test_short_run_learns_and_writes_a_model_that_plays(data, tmp_path):
    result = small_run(data, tmp_path)

    guessing = np.mean([np.log(len(options(b))) for b in data[1][6000:]])
    assert result["val_loss"] < 0.7 * guessing
    assert result["bytes"] == (tmp_path / "t.kilo").stat().st_size
    board = chess.Board()
    assert players.net_player(tmp_path / "t.kilo")(board) in board.legal_moves


@pytest.fixture
def one_thread():
    """With more, even two identical runs differ in the last digits."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def check_resuming(data, out, monkeypatch, crash_at, **kw):
    """Crash at a step, resume, and compare with a run that never stopped."""
    often = ["--log-every", "10", "--save-minutes", "0", "--trips", str(kw.pop("trips", 1))]
    small_run(data, out, *often, **kw)
    expected = (out / "t.kilo").read_bytes()
    steps = [r["step"] for r in map(json.loads, open(out / "t.jsonl")) if "step" in r]
    (out / "t.kilo").unlink()

    real, calls = training.losses, []

    def crash(*args):
        calls.append(1)
        if len(calls) == crash_at:
            raise KeyboardInterrupt
        return real(*args)

    with monkeypatch.context() as m:
        m.setattr(training, "losses", crash)
        with pytest.raises(KeyboardInterrupt):
            small_run(data, out, *often, **kw)
    assert not (out / "t.kilo").exists()

    small_run(data, out, *often, "--resume", **kw)
    assert (out / "t.kilo").read_bytes() == expected
    assert [r["step"] for r in map(json.loads, open(out / "t.jsonl")) if "step" in r] == steps
    return steps


# 118 steps, rounding starts after 70: stop before that, right at it and after it
@pytest.mark.parametrize("crash_at", [45, 71, 95])
def test_a_resumed_run_ends_up_the_same(data, tmp_path, monkeypatch, crash_at, one_thread):
    steps = check_resuming(data, tmp_path, monkeypatch, crash_at)
    assert steps == [*range(10, 111, 10), 118]


# 240 steps. The second trip starts after 125 and rounding after 144: stop in the
# first trip, early in the second one, and after rounding started
@pytest.mark.parametrize("crash_at", [65, 138, 195])
def test_a_resumed_run_with_two_trips_ends_up_the_same(
    data, tmp_path, monkeypatch, crash_at, one_thread
):
    steps = check_resuming(data, tmp_path, monkeypatch, crash_at, trips=2, positions=7680)
    assert steps[-1] == 240


def test_too_little_data_is_noticed_before_the_start(data, tmp_path):
    with pytest.raises(ValueError, match="not enough data"):
        small_run(data, tmp_path, positions=7680)
    assert not list(tmp_path.iterdir())


def test_resuming_with_other_settings_is_refused(data, tmp_path):
    small_run(data, tmp_path)
    with pytest.raises(ValueError, match="lr"):
        small_run(data, tmp_path, "--lr", "0.01", "--resume")


def test_a_batch_in_parts_gives_the_same_gradients(data):
    boards = data[1][:64]
    batch = make_batch(make_records(boards, [[(max(options(b)), 50)] for b in boards]))
    torch.manual_seed(0)
    model = Model(Config(dim=16, layers=2, passes=2, hidden=16))

    def gradients(split):
        model.zero_grad()
        loss = training.add_gradients(model, batch, split)
        return loss, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    (loss, whole), (loss_in_parts, parts) = gradients(1), gradients(4)
    assert loss_in_parts.item() == pytest.approx(loss.item(), rel=1e-5)
    assert (parts - whole).abs().max() < 1e-4 * whole.abs().max()


def test_a_batch_that_does_not_split_evenly_is_refused(data, tmp_path):
    with pytest.raises(ValueError, match="evenly"):
        small_run(data, tmp_path, "--split", "3")
    assert small_run(data, tmp_path, "--split", "4")["val_best"] > 0.5
