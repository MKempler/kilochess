import random

import chess
import numpy as np
import pytest

from kilochess.encoding import (
    NO_EP,
    NUM_MOVES,
    encode_board,
    index_to_move,
    legal_mask,
    move_to_index,
)


def random_positions(n, seed=0):
    rng = random.Random(seed)
    positions = []
    while len(positions) < n:
        board = chess.Board()
        for _ in range(rng.randint(0, 150)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        positions.append(board)
    return positions


POSITIONS = random_positions(1500)


def test_start_position():
    squares, castling, ep = encode_board(chess.Board())
    assert list(squares[:8]) == [4, 2, 3, 5, 6, 3, 2, 4]  # own back rank
    assert all(squares[8:16] == 1)
    assert all(squares[16:48] == 0)
    assert all(squares[48:56] == 7)
    assert list(squares[56:]) == [10, 8, 9, 11, 12, 9, 8, 10]
    assert list(castling) == [1, 1, 1, 1]
    assert ep == NO_EP


def test_black_sees_own_pieces_at_the_bottom():
    board = chess.Board()
    board.push_san("e4")
    squares, _, _ = encode_board(board)
    # black's pieces are "own" and sit on ranks 1-2 after mirroring
    assert list(squares[:8]) == [4, 2, 3, 5, 6, 3, 2, 4]
    assert all(squares[8:16] == 1)
    # white's e-pawn is now on e5 from black's view (e4 mirrored)
    assert squares[chess.E5] == 7


@pytest.mark.parametrize("board", POSITIONS[:300])
def test_color_flipped_position_encodes_the_same(board):
    a = encode_board(board)
    b = encode_board(board.mirror())
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])
    assert a[2] == b[2]


def test_moves_round_trip_and_mask_matches_legal_moves():
    for board in POSITIONS:
        legal = list(board.legal_moves)
        indices = [move_to_index(m, board.turn) for m in legal]
        assert len(set(indices)) == len(legal), board.fen()
        assert all(0 <= i < NUM_MOVES for i in indices)
        for m, i in zip(legal, indices):
            assert index_to_move(i, board) == m, (board.fen(), m)
        assert legal_mask(board).sum() == len(legal)


def test_mirrored_moves_share_indices():
    for board in POSITIONS[:300]:
        flipped = board.mirror()
        for m in board.legal_moves:
            fm = chess.Move(
                chess.square_mirror(m.from_square),
                chess.square_mirror(m.to_square),
                m.promotion,
            )
            assert move_to_index(m, board.turn) == move_to_index(fm, flipped.turn)


@pytest.mark.parametrize(
    "fen",
    [
        "r1n4k/1P6/8/8/8/8/8/7K w - - 0 1",  # push or capture either way
        "7k/8/8/8/8/8/1p6/R1N4K b - - 0 1",  # same thing for black
        "7k/P7/8/8/8/8/8/7K w - - 0 1",  # a-file edge
        "k7/7P/8/8/8/8/8/K7 w - - 0 1",  # h-file edge
    ],
)
def test_promotions(fen):
    board = chess.Board(fen)
    promos = [m for m in board.legal_moves if m.promotion]
    assert promos and len(promos) % 4 == 0
    indices = {move_to_index(m, board.turn) for m in promos}
    assert len(indices) == len(promos)
    for m in promos:
        assert index_to_move(move_to_index(m, board.turn), board) == m


def test_castling_both_sides():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
    _, castling, _ = encode_board(board)
    assert list(castling) == [1, 1, 1, 1]
    for san in ("O-O", "O-O-O"):
        m = board.parse_san(san)
        i = move_to_index(m, board.turn)
        assert i // 64 == chess.E1  # black's king, seen from black's side
        assert index_to_move(i, board) == m


def test_castling_rights_are_own_first():
    # white has lost both rights, black still has kingside; black to move
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b k - 0 1")
    _, castling, _ = encode_board(board)
    assert list(castling) == [1, 0, 0, 0]


def test_en_passant():
    board = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    board.push_san("e4")
    _, _, ep = encode_board(board)
    assert ep == chess.square_file(chess.E3)
    m = board.parse_san("dxe3")
    assert index_to_move(move_to_index(m, board.turn), board) == m


def test_double_push_without_capture_has_no_ep():
    board = chess.Board()
    board.push_san("e4")
    assert encode_board(board)[2] == NO_EP
