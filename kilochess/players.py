"""Simple players for testing the evaluation tools."""

import atexit
import random
import shutil
import subprocess

import chess


def random_player(seed: int = 0):
    rng = random.Random(seed)

    def play(board: chess.Board) -> chess.Move:
        return rng.choice(list(board.legal_moves))

    return play


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def _material(board: chess.Board, color: chess.Color) -> int:
    return sum(
        value * (len(board.pieces(piece, color)) - len(board.pieces(piece, not color)))
        for piece, value in PIECE_VALUES.items()
    )


def greedy_player(seed: int = 0):
    """A floor opponent a bit above random: plays mate in one if it has one,
    otherwise the move that leaves it with the most material, looking at the
    opponent's best immediate recapture. Ties are broken at random."""
    rng = random.Random(seed)

    def score(board: chess.Board, move: chess.Move) -> float:
        me = board.turn
        board.push(move)
        try:
            if board.is_checkmate():
                return float("inf")
            replies = list(board.legal_moves)
            if not replies:
                return 0.0  # stalemate
            worst = float("inf")
            for reply in replies:
                board.push(reply)
                worst = min(worst, -1000.0 if board.is_checkmate() else _material(board, me))
                board.pop()
            return worst
        finally:
            board.pop()

    def play(board: chess.Board) -> chess.Move:
        scored = [(score(board, m), m) for m in board.legal_moves]
        best = max(s for s, _ in scored)
        return rng.choice([m for s, m in scored if s == best])

    return play


class UCIEngine:
    """Minimal blocking UCI client over a subprocess.

    python-chess's SimpleEngine intermittently hung for us on Python 3.14
    (waiting forever on bestmove), so this talks to the engine directly.
    """

    def __init__(
        self,
        path: str,
        options: dict[str, object] | None = None,
        args: list[str] | None = None,
    ):
        self.proc = subprocess.Popen(
            [path, *(args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")
        for name, value in (options or {}).items():
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._wait_for("readyok")
        atexit.register(self.quit)

    def _send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, prefix: str) -> str:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            if line.startswith(prefix):
                return line.strip()

    def bestmove(self, board: chess.Board, go: str) -> chess.Move:
        """go is the rest of the UCI go command, e.g. "movetime 50" or "nodes 1"."""
        moves = " ".join(m.uci() for m in board.move_stack)
        position = f"position fen {board.root().fen()}"
        self._send(f"{position} moves {moves}" if moves else position)
        self._send(f"go {go}")
        return chess.Move.from_uci(self._wait_for("bestmove").split()[1])

    def quit(self) -> None:
        if self.proc.poll() is None:
            self._send("quit")
            self.proc.wait(timeout=5)


def stockfish_player(movetime_ms: int = 50, path: str | None = None):
    """Full-strength Stockfish at a fixed time per move. Used as a sanity check:
    it should solve nearly every puzzle (DeepMind report 99.8% at 50 ms)."""
    path = path or shutil.which("stockfish")
    if path is None:
        raise RuntimeError("stockfish not found on PATH")
    engine = UCIEngine(path, {"Threads": 1, "Hash": 64})

    def play(board: chess.Board) -> chess.Move:
        return engine.bestmove(board, f"movetime {movetime_ms}")

    return play


def lc0_player(weights: str, path: str | None = None):
    """An lc0 network with no search: one node per move, so it plays straight
    from the network (how the Maia authors run Maia, and DeepMind's "Leela
    policy-only" setting)."""
    path = path or shutil.which("lc0")
    if path is None:
        raise RuntimeError("lc0 not found on PATH")
    engine = UCIEngine(path, {"Threads": 1}, args=[f"--weights={weights}"])

    def play(board: chess.Board) -> chess.Move:
        return engine.bestmove(board, "nodes 1")

    return play


def net_player(weights: str, avoid_repeats: bool = False, vary_opening: bool = False):
    """One of our own models: the move it likes best, from one look at the board.
    avoid_repeats and vary_opening are rules outside the model, see best_moves."""
    from kilochess.model import best_moves, load  # only needs torch when used

    model = load(weights)
    rng = random.Random() if vary_opening else None
    return lambda board: best_moves(
        model, [board], avoid_repeats=avoid_repeats, vary_opening=rng
    )[0]


PLAYERS = {
    "random": random_player,
    "greedy": greedy_player,
    "stockfish": stockfish_player,
    "lc0": lc0_player,
    "net": net_player,
}
