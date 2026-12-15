"""Turn the Lichess evaluation database into shuffled training shards.

  python scripts/prepare_evals.py lichess_db_eval.jsonl.zst shards/evals

Writes train-000.bin, train-001.bin, ... and val.bin, all raw arrays of
kilochess.evals.RECORD, plus stats.json. Positions from the benchmark puzzles
are left out. Each board goes to a shard picked by its hash, and every shard is
shuffled at the end, so reading the shards in order gives well mixed data.

Needs the zstd command line tool.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from kilochess.evals import MAX_LINES, RECORD, convert, puzzle_keys
from kilochess.puzzles import load_puzzles

VAL_ONE_IN = 2000  # about 200k positions of the full database
CHUNK_BYTES = 8 << 20

_skip: set[int] = set()
_shards = 0


def _init(skip: set[int], shards: int) -> None:
    global _skip, _shards
    _skip, _shards = skip, shards


def _convert_chunk(chunk: bytes) -> tuple[dict[int, bytes], Counter]:
    """Records for each output file (-1 is validation) and some counts."""
    stats, rows, dest = Counter(), [], []
    for line in chunk.splitlines():
        stats["read"] += 1
        result = convert(line)
        if result is None:
            stats["chess960"] += 1
            continue
        key, row = result
        if key in _skip:
            stats["in_puzzles"] += 1
            continue
        stats[f"lines_{row[3]}"] += 1
        rows.append(row)
        dest.append(-1 if key % VAL_ONE_IN == 0 else (key // VAL_ONE_IN) % _shards)
    records, dest = np.array(rows, dtype=RECORD), np.array(dest, dtype=np.int64)
    return {int(d): records[dest == d].tobytes() for d in np.unique(dest)}, stats


def _chunks(stream, limit: int | None):
    """Blocks of whole lines."""
    rest, lines = b"", 0
    while block := stream.read(CHUNK_BYTES):
        head, newline, tail = block.rpartition(b"\n")
        if not newline:
            rest += block
            continue
        chunk, rest = rest + head, tail
        yield chunk
        lines += chunk.count(b"\n") + 1
        if limit is not None and lines >= limit:
            return
    if rest:
        yield rest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--puzzles", default="data/puzzles.csv")
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--limit", type=int, help="stop after about this many positions")
    parser.add_argument("--total", type=int, default=418_731_891, help="for the time estimate")
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    skip = puzzle_keys(load_puzzles(args.puzzles))
    print(f"leaving out {len(skip):,} puzzle boards", flush=True)
    total = min(args.total, args.limit or args.total)

    names = {i: f"train-{i:03d}.bin" for i in range(args.shards)} | {-1: "val.bin"}
    files = {i: open(args.out / name, "wb") for i, name in names.items()}
    stats: Counter = Counter()
    start = shown = time.monotonic()

    zstd = subprocess.Popen(["zstd", "-dc", str(args.source)], stdout=subprocess.PIPE)
    with Pool(args.workers, _init, (skip, args.shards)) as pool:
        # imap reads ahead without limit, so hand out a bounded batch at a time
        chunks = _chunks(zstd.stdout, args.limit)
        while True:
            batch = [c for _, c in zip(range(args.workers * 4), chunks)]
            if not batch:
                break
            for parts, counts in pool.imap_unordered(_convert_chunk, batch):
                stats += counts
                for i, data in parts.items():
                    files[i].write(data)
            now = time.monotonic()
            if now - shown > 10:
                shown = now
                rate = stats["read"] / (now - start)
                left = max(0, total - stats["read"]) / rate / 60
                print(f"{stats['read']:,} of {total:,}, {rate:,.0f}/s, {left:.0f} min left", flush=True)
    for f in files.values():
        f.close()
    zstd.stdout.close()
    code = zstd.wait()
    if args.limit is None and code != 0:
        sys.exit(f"zstd failed with code {code}, the source file may be incomplete")

    print("shuffling", flush=True)
    rng = np.random.default_rng(0)
    for i, name in names.items():
        path = args.out / name
        records = np.fromfile(path, dtype=RECORD)
        records[rng.permutation(len(records))].tofile(path)
        stats["val" if i == -1 else "train"] += len(records)

    (args.out / "stats.json").write_text(json.dumps(dict(stats), indent=2) + "\n")
    print(f"done in {(time.monotonic() - start) / 60:.1f} min")
    for key in ["read", "chess960", "in_puzzles", "train", "val"]:
        print(f"  {key}: {stats[key]:,}")
    kept = stats["train"] + stats["val"]
    for n in range(1, MAX_LINES + 1):
        print(f"  {n} lines: {stats[f'lines_{n}'] / kept:.1%}")


if __name__ == "__main__":
    main()
