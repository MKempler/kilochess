"""Board and move encoding.

The model always sees the board from the side to move. When black is to move
the board is mirrored (flipped top to bottom, colors swapped), so the model
always plays "white" moving up the board.

Board: 64 square tokens (0 empty, 1-6 own P N B R Q K, 7-12 their P N B R Q K),
plus 4 castling flags (own K, own Q, their K, their Q) and an en passant file
(0-7, or 8 for none).

Moves: from_square * 64 + to_square for normal moves, castling (king's two-square
move) and queen promotions, then 72 extra slots for under-promotions
(knight, bishop, rook x 8 files x 3 directions).
"""

import chess
import numpy as np

NUM_SQUARE_TOKENS = 13
NO_EP = 8
NUM_FROM_TO = 64 * 64
UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
NUM_MOVES = NUM_FROM_TO + len(UNDERPROMOTIONS) * 8 * 3


def orient(board: chess.Board) -> chess.Board:
    """The board as the side to move sees it (always white to move)."""
    return board if board.turn == chess.WHITE else board.mirror()


def orient_move(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Map a move between real and oriented coordinates (works both ways)."""
    if turn == chess.WHITE:
        return move
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        move.promotion,
    )


def encode_board(board: chess.Board) -> tuple[np.ndarray, np.ndarray, int]:
    b = orient(board)
    squares = np.zeros(64, dtype=np.uint8)
    for sq, piece in b.piece_map().items():
        squares[sq] = piece.piece_type + (0 if piece.color == chess.WHITE else 6)
    castling = np.array(
        [
            b.has_kingside_castling_rights(chess.WHITE),
            b.has_queenside_castling_rights(chess.WHITE),
            b.has_kingside_castling_rights(chess.BLACK),
            b.has_queenside_castling_rights(chess.BLACK),
        ],
        dtype=np.uint8,
    )
    # only count en passant when the capture is actually legal, so the same
    # position always encodes the same way
    ep = chess.square_file(b.ep_square) if b.has_legal_en_passant() else NO_EP
    return squares, castling, ep


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    m = orient_move(move, turn)
    if m.promotion in UNDERPROMOTIONS:
        piece = UNDERPROMOTIONS.index(m.promotion)
        from_file = chess.square_file(m.from_square)
        direction = chess.square_file(m.to_square) - from_file + 1  # 0, 1, 2
        return NUM_FROM_TO + piece * 24 + from_file * 3 + direction
    return m.from_square * 64 + m.to_square


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of move_to_index. Pawn moves to the last rank in the from-to
    range are queen promotions."""
    if index >= NUM_FROM_TO:
        piece, rest = divmod(index - NUM_FROM_TO, 24)
        from_file, direction = divmod(rest, 3)
        to_file = from_file + direction - 1
        if not 0 <= to_file <= 7:
            raise ValueError(f"index {index} points off the board")
        m = chess.Move(
            chess.square(from_file, 6),
            chess.square(to_file, 7),
            UNDERPROMOTIONS[piece],
        )
    else:
        from_sq, to_sq = divmod(index, 64)
        promotion = None
        if (
            orient(board).piece_type_at(from_sq) == chess.PAWN
            and chess.square_rank(to_sq) == 7
        ):
            promotion = chess.QUEEN
        m = chess.Move(from_sq, to_sq, promotion)
    return orient_move(m, board.turn)


def legal_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(NUM_MOVES, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_index(move, board.turn)] = True
    return mask
