# env/utils.py
import numpy as np

def sq_to_rc(sq):
    return divmod(sq, 8)  # (row, col)

def rc_to_sq(r, c):
    return r * 8 + c

def in_bounds(r, c):
    return 0 <= r < 8 and 0 <= c < 8

def king_adjacent(sq1, sq2):
    r1, c1 = sq_to_rc(sq1)
    r2, c2 = sq_to_rc(sq2)
    return max(abs(r1 - r2), abs(c1 - c2)) == 1 or (r1 == r2 and c1 == c2)

def all_squares():
    return list(range(64))

def print_board_from_coords(wk, wr, bk, side_to_move='W'):
    board = [['.' for _ in range(8)] for __ in range(8)]
    r, c = sq_to_rc(wk); board[r][c] = 'K'
    r, c = sq_to_rc(wr); board[r][c] = 'R'
    r, c = sq_to_rc(bk); board[r][c] = 'k'
    lines = []
    for r in range(8):
        lines.append(' '.join(board[r]))
    return '\n'.join(lines) + f"\nSide: {side_to_move}\nWK:{wk} WR:{wr} BK:{bk}"
