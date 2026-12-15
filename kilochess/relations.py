"""Which squares see and attack each other, worked out from the current board.

Nothing here is learned and nothing looks at future moves. The model gets these
as extra links between squares, so it doesn't have to spend weights on learning
how the pieces move. The choice of relations follows chess-nn
(github.com/KilroyHere/chess-nn), which measured what they are worth.

relations(squares) is (batch, 10, 64, 64). Entry [b, r, i, j] is true when
relation r holds from square i to square j, seen from the side to move.
"""

import torch

NAMES = (
    "line",  # same rank or file, nothing in between
    "diagonal",  # same diagonal, nothing in between
    "line_own",  # same rank or file, one piece in between, ours
    "line_their",  # ... theirs
    "diagonal_own",
    "diagonal_their",
    "knight",  # a knight's move apart
    "king",  # next to each other
    "attacks",  # the piece on i attacks or defends j
    "attacked_by",  # the piece on j attacks or defends i
)
NUM_RELATIONS = len(NAMES)


def geometry() -> dict[str, torch.Tensor]:
    """Constant tables for an empty board."""
    sq = torch.arange(64)
    rank, file = sq // 8, sq % 8
    up = rank[None] - rank[:, None]  # [i, j]: ranks from i to j
    right = file[None] - file[:, None]
    far = torch.maximum(up.abs(), right.abs())
    line = ((up == 0) | (right == 0)) & (far > 0)
    diagonal = (up.abs() == right.abs()) & (far > 0)

    between = torch.zeros(64, 64, 64)  # [i, j, k]: k is strictly between i and j
    for i, j in (line | diagonal).nonzero().tolist():
        n = int(far[i, j])
        step = (j - i) // n
        between[i, j, [i + step * s for s in range(1, n)]] = 1

    return {
        "line": line,
        "diagonal": diagonal,
        "knight": (up * right).abs() == 2,
        "king": far == 1,
        "pawn": (up == 1) & (right.abs() == 1),
        "their_pawn": (up == -1) & (right.abs() == 1),
        "between": between.reshape(64 * 64, 64),
    }


def relations(squares: torch.Tensor, geo: dict[str, torch.Tensor]) -> torch.Tensor:
    """squares: (batch, 64) tokens as in encoding.py. geo: geometry() on the same device."""
    own = (squares >= 1) & (squares <= 6)
    their = squares >= 7
    own_between = (own.float() @ geo["between"].T).view(-1, 64, 64)
    their_between = (their.float() @ geo["between"].T).view(-1, 64, 64)
    total = own_between + their_between
    clear, one_own = total == 0, (total == 1) & (own_between == 1)
    one_their = (total == 1) & (their_between == 1)
    line, diagonal = geo["line"] & clear, geo["diagonal"] & clear

    def on(*tokens):  # (batch, 64, 1): is one of these pieces on square i
        return torch.stack([squares == t for t in tokens]).any(0)[:, :, None]

    attacks = (
        (on(1) & geo["pawn"])
        | (on(7) & geo["their_pawn"])
        | (on(2, 8) & geo["knight"])
        | (on(3, 9, 5, 11) & diagonal)
        | (on(4, 10, 5, 11) & line)
        | (on(6, 12) & geo["king"])
    )
    return torch.stack(
        [
            line,
            diagonal,
            geo["line"] & one_own,
            geo["line"] & one_their,
            geo["diagonal"] & one_own,
            geo["diagonal"] & one_their,
            geo["knight"].expand_as(line),
            geo["king"].expand_as(line),
            attacks,
            attacks.transpose(1, 2),
        ],
        dim=1,
    )
