"""Puzzle benchmark: DeepMind's 10k Lichess puzzles (searchless_chess data/puzzles.csv).

Each row has a FEN and a list of UCI moves. The FEN is the position *before*
the opponent's move: moves[0] is the opponent's, then the solver and the
opponent alternate. A player solves the puzzle by finding every solver move.

Two scores:
  strict  - every solver move must match the solution
  lenient - DeepMind's rule (searchless_chess/src/puzzles.py): a different move
            still counts if it gives checkmate
"""

import argparse
import csv
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import chess

Player = Callable[[chess.Board], chess.Move]

RATING_BANDS = [(0, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 9999)]


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    rating: int
    fen: str
    moves: tuple[str, ...]


@dataclass(frozen=True)
class Result:
    puzzle: Puzzle
    strict: bool
    lenient: bool


def load_puzzles(path: str, limit: int | None = None) -> list[Puzzle]:
    puzzles = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            puzzles.append(
                Puzzle(
                    puzzle_id=row["PuzzleId"],
                    rating=int(row["Rating"]),
                    fen=row["FEN"],
                    moves=tuple(row["Moves"].split()),
                )
            )
            if limit is not None and len(puzzles) >= limit:
                break
    return puzzles


def solve(puzzle: Puzzle, player: Player) -> Result:
    board = chess.Board(puzzle.fen)
    for i, move in enumerate(puzzle.moves):
        if i % 2 == 1:
            predicted = player(board.copy())
            if predicted not in board.legal_moves:
                raise ValueError(f"illegal move {predicted} in {board.fen()}")
            if predicted.uci() != move:
                board.push(predicted)
                return Result(puzzle, strict=False, lenient=board.is_checkmate())
        board.push(chess.Move.from_uci(move))
    return Result(puzzle, strict=True, lenient=True)


def solve_together(
    puzzles: list[Puzzle], pick: Callable[[list[chess.Board]], list[chess.Move]]
) -> list[Result]:
    """Same rules as solve(), but every puzzle moves forward at once. pick takes a
    list of boards and returns a move for each, so a network can do them in batches."""
    boards = [chess.Board(p.fen) for p in puzzles]
    results: list[Result | None] = [None] * len(puzzles)
    live, ply = list(range(len(puzzles))), 0
    while live:
        still = []
        for i in live:  # the opponent's move, or the end of the solution
            moves = puzzles[i].moves
            if ply < len(moves):
                boards[i].push_uci(moves[ply])
            if ply + 1 < len(moves):
                still.append(i)
            else:
                results[i] = Result(puzzles[i], strict=True, lenient=True)
        live = []
        for i, move in zip(still, pick([boards[i] for i in still]) if still else []):
            if move not in boards[i].legal_moves:
                raise ValueError(f"illegal move {move} in {boards[i].fen()}")
            boards[i].push(move)
            if move.uci() == puzzles[i].moves[ply + 1]:
                live.append(i)
            else:
                results[i] = Result(puzzles[i], strict=False, lenient=boards[i].is_checkmate())
        ply += 2
    return results


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def solve_all(puzzles: list[Puzzle], player, every: int = 500) -> list[Result]:
    """solve() over a list, printing progress and a time estimate to stderr."""
    results = []
    start = time.time()
    for i, puzzle in enumerate(puzzles, 1):
        results.append(solve(puzzle, player))
        if i % every == 0 and i < len(puzzles):
            elapsed = time.time() - start
            left = elapsed / i * (len(puzzles) - i)
            solved = sum(r.strict for r in results)
            print(
                f"{i}/{len(puzzles)}  {100 * solved / i:.1f}% so far  "
                f"{elapsed / 60:.1f} min in, ~{left / 60:.1f} min left",
                file=sys.stderr,
                flush=True,
            )
    return results


def summarize(results: list[Result]) -> str:
    def line(label, rs):
        n = len(rs)
        parts = [f"{label:<12} n={n:<6}"]
        for rule in ("strict", "lenient"):
            k = sum(getattr(r, rule) for r in rs)
            lo, hi = wilson(k, n)
            pct = 100 * k / n if n else 0.0
            parts.append(f"{rule} {pct:5.1f}% [{100 * lo:4.1f}, {100 * hi:4.1f}]")
        return "  ".join(parts)

    lines = [line("all", results)]
    for lo, hi in RATING_BANDS:
        band = [r for r in results if lo <= r.puzzle.rating < hi]
        if band:
            label = f"{lo}+" if hi == 9999 else f"{lo}-{hi - 1}"
            lines.append(line(label, band))
    return "\n".join(lines)


def main() -> None:
    from kilochess import players

    parser = argparse.ArgumentParser(description="Score a player on the puzzles.")
    parser.add_argument("--puzzles", default="data/puzzles.csv")
    parser.add_argument("--player", default="random", choices=sorted(players.PLAYERS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--weights", help="network file, for lc0 and net")
    args = parser.parse_args()

    puzzles = load_puzzles(args.puzzles, args.limit)
    kwargs = {"weights": args.weights} if args.weights else {}
    player = players.PLAYERS[args.player](**kwargs)
    start = time.time()
    results = solve_all(puzzles, player)
    elapsed = time.time() - start
    name = args.player + (f" ({args.weights})" if args.weights else "")
    print(f"{name} on {len(puzzles)} puzzles ({elapsed:.1f}s)")
    print(summarize(results))


if __name__ == "__main__":
    main()
