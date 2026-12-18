"""Train a model on the Lichess shards.

python -m kilochess.train --name looped --dim 80 --layers 7 --passes 2 --hidden 136

Learns from a mix of the teacher's move preferences and Stockfish's lines. The
learning rate is constant, then falls to zero over the last quarter. From 60% of
the run on, the weights are rounded to what the file can store. The packed file
is what gets scored on the puzzles at the end, not the model in memory.

Everything needed to carry on is saved every few minutes. After a crash, run the
same command again with --resume.
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from kilochess.batches import Batches, make_batch
from kilochess.evals import RECORD
from kilochess.model import Config, Model, best_moves, load, save
from kilochess.puzzles import load_puzzles, solve_together, summarize
from kilochess.rounding import start_rounding, weights


def move_log_probs(scores: torch.Tensor, batch: dict) -> torch.Tensor:
    """Log probabilities over the legal moves only."""
    picked = scores.gather(1, batch["moves"]).masked_fill(~batch["legal"], -1e9)
    return F.log_softmax(picked, -1).masked_fill(~batch["legal"], 0)


def losses(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    scores, win = model(batch["squares"], batch["castling"], batch["ep"])
    move_loss = -(batch["target"] * move_log_probs(scores, batch)).sum(-1).mean()
    return move_loss, F.binary_cross_entropy_with_logits(win, batch["win"])


def add_gradients(model, batch: dict, split: int = 1) -> torch.Tensor:
    """Backpropagate one batch and return its move loss. In parts it needs less
    memory, and the gradients add up to the same thing."""
    total = 0.0
    for k in range(split):
        part = {name: v.chunk(split)[k] for name, v in batch.items()}
        move_loss, win_loss = losses(model, part)
        ((move_loss + 0.5 * win_loss) / split).backward()
        total += move_loss.detach() / split
    return total


@torch.no_grad()
def validate(model, batches: list[dict]) -> tuple[float, float]:
    """Move loss against Stockfish's lines, and how often the first choice agrees."""
    loss = hits = n = 0
    for b in batches:
        log_probs = move_log_probs(model(b["squares"], b["castling"], b["ep"])[0], b)
        loss -= (b["target"] * log_probs).sum().item()
        best = log_probs.masked_fill(~b["legal"], -1e9).argmax(-1)
        hits += (best == b["target"].argmax(-1)).sum().item()
        n += len(best)
    return loss / n, hits / n


def speed_at(step: int, steps: int, warmup: int) -> float:
    """The learning rate as a share of its full value."""
    return min(1.0, step / warmup, (steps - step) / (0.25 * steps))


# a run can only be resumed with the same values for these
FIXED = "dim layers passes hidden positions trips batch lr adam_lr teacher_share seed".split()


def save_state(path: str, state: dict) -> None:
    """Replaces the old file only once the new one is safely on disk."""
    with open(path + ".new", "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".new", path)


def load_state(path: str, args) -> dict:
    state = torch.load(path, map_location=args.device)
    for name in FIXED:
        if state["args"][name] != getattr(args, name):
            raise ValueError(
                f"can't resume: the saved run has {name} {state['args'][name]}, "
                f"this one {getattr(args, name)}"
            )
    return state


def train(args) -> dict:
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = args.device
    cfg = Config(dim=args.dim, layers=args.layers, passes=args.passes, hidden=args.hidden)
    model = Model(cfg).to(device)
    averaged = copy.deepcopy(model).requires_grad_(False)

    big = [w.raw for w in weights(model) if w.bits == 4]
    ids = {id(p) for p in big}
    rest = [p for p in model.parameters() if id(p) not in ids]
    muon = torch.optim.Muon(big, lr=args.lr, momentum=0.95, weight_decay=0)
    adam = torch.optim.AdamW(rest, lr=args.adam_lr, weight_decay=0)

    if args.batch % args.split:
        raise ValueError("the batch must divide evenly by --split")
    steps = int(args.positions) // args.batch
    warmup = max(1, min(500, steps // 10))
    round_from = int(0.6 * steps)
    enough = Batches(args.data, args.batch, args.teacher_share, trips=args.trips).available()
    if steps > enough:
        raise ValueError(
            f"not enough data: {args.trips} trip(s) have {enough * args.batch} positions, "
            f"this run needs {steps * args.batch}"
        )

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, args.name)
    done, minutes = 0, 0.0
    if args.resume:
        state = load_state(path + ".state", args)
        done, minutes = state["step"], state["minutes"]
        if done > round_from:
            for w in weights(model) + weights(averaged):
                w.rounding = True
        for name, part in (("model", model), ("averaged", averaged), ("muon", muon), ("adam", adam)):
            part.load_state_dict(state[name])
        del state

    stream = torch.utils.data.DataLoader(
        Batches(args.data, args.batch, args.teacher_share, skip=done, trips=args.trips),
        batch_size=None,
        num_workers=args.workers,
        prefetch_factor=8 if args.workers else None,
        pin_memory=device == "cuda",
    )
    held_out = np.memmap(os.path.join(args.data, "val.bin"), RECORD, "r")[: args.val_positions]
    val = [
        {k: v.to(device) for k, v in make_batch(np.array(held_out[i : i + 2048])).items()}
        for i in range(0, len(held_out), 2048)
    ]

    log = open(path + ".jsonl", "a" if args.resume else "w")

    def note(record: dict) -> None:
        log.write(json.dumps(record) + "\n")
        log.flush()
        print("  ".join(f"{k} {v}" for k, v in record.items()), flush=True)

    note({"config": vars(args), "numbers": sum(w.raw.numel() for w in weights(model))})
    if args.resume:
        note({"resumed_after": done})
    run = torch.compile(model) if args.compile else model
    last = last_save = time.time()
    start = last - 60 * minutes
    last_step = done
    source = iter(stream)
    for step in range(done + 1, steps + 1):
        if step == round_from + 1:
            start_rounding(model)
            for a, w in zip(weights(averaged), weights(model)):
                a.load_state_dict(w.state_dict())
                a.rounding = True
            run = torch.compile(model) if args.compile else model
        batch = next(source, None)
        if batch is None:
            raise RuntimeError(f"ran out of positions at step {step} of {steps}")
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        for opt, lr in ((muon, args.lr), (adam, args.adam_lr)):
            for group in opt.param_groups:
                group["lr"] = lr * speed_at(step, steps, warmup)
        move_loss = add_gradients(run, batch, args.split)
        for opt in (muon, adam):
            opt.step()
            opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(averaged.parameters()), list(model.parameters()), 0.002)

        if step % args.log_every == 0 or step == steps:
            loss = move_loss.item()  # also waits for the GPU, so the timing is right
            if loss != loss:
                raise RuntimeError(f"training blew up at step {step}")
            now = time.time()
            record = {
                "step": step,
                "positions": step * args.batch,
                "loss": round(loss, 4),
                "per_second": round((step - last_step) * args.batch / (now - last)),
                "minutes": round((now - start) / 60, 1),
                "minutes_left": round((now - start) / step * (steps - step) / 60, 1),
            }
            if step % (10 * args.log_every) == 0:
                record["val_loss"], record["val_best"] = (round(x, 4) for x in validate(model, val))
            note(record)
            if now - last_save >= 60 * args.save_minutes or step == steps:
                save_state(
                    path + ".state",
                    {
                        "args": vars(args),
                        "step": step,
                        "minutes": (now - start) / 60,
                        "model": model.state_dict(),
                        "averaged": averaged.state_dict(),
                        "muon": muon.state_dict(),
                        "adam": adam.state_dict(),
                    },
                )
                last_save = now
            last, last_step = time.time(), step

    # keep the last weights or their running average, whichever does better on
    # held-out positions. The puzzles are not used to choose anything.
    tried = {"last": model, "averaged": averaged}
    scores = {k: validate(m, val) for k, m in tried.items()}
    pick = min(scores, key=lambda k: scores[k][0])
    size = save(tried[pick], path + ".kilo")
    final = load(path + ".kilo", device)
    record = {"bytes": size, "kept": pick}
    record["val_loss"], record["val_best"] = (round(x, 4) for x in validate(final, val))
    if args.puzzles:
        results = solve_together(load_puzzles(args.puzzles), lambda b: best_moves(final, b))
        for rule in ("strict", "lenient"):
            record[rule] = round(100 * sum(getattr(r, rule) for r in results) / len(results), 2)
        print(summarize(results))
    note(record)
    return record


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a model on the Lichess shards.")
    p.add_argument("--name", required=True)
    p.add_argument("--data", default=os.path.expanduser("~/data/evals"))
    p.add_argument("--out", default="runs")
    p.add_argument("--puzzles", default="data/puzzles.csv", help="empty to skip scoring")
    p.add_argument("--dim", type=int, default=80)
    p.add_argument("--layers", type=int, default=7)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--hidden", type=int, default=136)
    p.add_argument("--positions", type=float, default=20e6)
    p.add_argument("--trips", type=int, default=1, help="how often to go through the data")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--split", type=int, default=1, help="do each batch in parts, to save memory")
    p.add_argument("--lr", type=float, default=0.02, help="Muon, for the 4-bit weights")
    p.add_argument("--adam-lr", type=float, default=0.003, help="everything else")
    p.add_argument("--teacher-share", type=float, default=0.8)
    p.add_argument("--val-positions", type=int, default=40960)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-minutes", type=float, default=10, help="how often to save the run")
    p.add_argument("--resume", action="store_true", help="carry on from the last save")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
