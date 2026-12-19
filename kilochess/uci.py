"""Serve one of our players over UCI, so game tools like fastchess can run it.

  python -m kilochess.uci --player greedy

Only what fastchess needs: uci, isready, ucinewgame, position, go, quit.
Time controls are ignored; our players move instantly.
"""

import argparse
import sys

import chess

from kilochess import players


def parse_position(tokens: list[str]) -> chess.Board:
    if tokens[0] == "startpos":
        board, rest = chess.Board(), tokens[1:]
    elif tokens[0] == "fen":
        board, rest = chess.Board(" ".join(tokens[1:7])), tokens[7:]
    else:
        raise ValueError(f"bad position command: {tokens}")
    if rest and rest[0] == "moves":
        for uci in rest[1:]:
            board.push_uci(uci)
    return board


def serve(name: str, play, inp=sys.stdin, out=sys.stdout) -> None:
    def send(line: str) -> None:
        out.write(line + "\n")
        out.flush()

    board = chess.Board()
    for line in inp:
        tokens = line.split()
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "uci":
            send(f"id name kilochess-{name}")
            send("id author kilochess")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            board = parse_position(tokens[1:])
        elif cmd == "go":
            send(f"bestmove {play(board).uci()}")
        elif cmd == "quit":
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a kilochess player as a UCI engine.")
    parser.add_argument("--player", required=True, choices=["random", "greedy", "net"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", help="model file, for net")
    parser.add_argument(
        "--avoid-repeats", action="store_true", help="for net: don't repeat positions when winning"
    )
    parser.add_argument(
        "--vary-opening", action="store_true", help="for net: don't play the same first moves"
    )
    args = parser.parse_args()
    if args.player == "net":
        kwargs = {
            "weights": args.weights,
            "avoid_repeats": args.avoid_repeats,
            "vary_opening": args.vary_opening,
        }
    else:
        kwargs = {"seed": args.seed}
    serve(args.player, players.PLAYERS[args.player](**kwargs))


if __name__ == "__main__":
    main()
