# env/krk_env.py
import random
import copy
import numpy as np
from env.utils import sq_to_rc, rc_to_sq, in_bounds, king_adjacent, all_squares, print_board_from_coords

class KRKEnv:
    def __init__(self, max_moves=200):
        self.max_moves = max_moves
        self.reset()
    
    def reset(self, randomize=True):
        """
        Creates a legal starting position.
        If randomize=False will set a canonical start (white king & rook vs black king).
        """
        self.history = []
        self.move_count = 0
        self.done = False
        self.info = {}
        if not randomize:
            # Classic: White king on e1 (4), rook on h1 (7), black king on e8 (60)
            self.wk, self.wr, self.bk = 4, 7, 60
            self.side = 'W'
            self._record_position()
            return self._get_obs()
        # generate random legal position (simple)
        while True:
            wk = random.choice(all_squares())
            wr = random.choice(all_squares())
            bk = random.choice(all_squares())
            if len({wk, wr, bk}) < 3:
                continue
            # kings not adjacent
            if king_adjacent(wk, bk):
                continue
            # rook not placed where it can be immediately captured (but bk can't capture rook adjacent since kings can't be adjacent)
            # ensure not already in check for white to move with illegal state
            self.wk, self.wr, self.bk, self.side = wk, wr, bk, random.choice(['W','B'])
            if not self._is_legal_position():
                continue
            self._record_position()
            return self._get_obs()
    
    def _get_obs(self):
        # 8x8x3 binary planes + side bit
        board = np.zeros((3,8,8), dtype=np.float32)
        r,c = sq_to_rc(self.wk); board[0,r,c]=1.0
        r,c = sq_to_rc(self.wr); board[1,r,c]=1.0
        r,c = sq_to_rc(self.bk); board[2,r,c]=1.0
        side = 1.0 if self.side=='W' else 0.0
        return {'planes': board, 'side': side, 'wk':self.wk,'wr':self.wr,'bk':self.bk}
    
    def legal_actions(self):
        """
        Returns list of action indices (0..4095) that are legal for current side.
        Action encoding: from_sq*64 + to_sq
        """
        actions = []
        if self.side == 'W':
            # white can move King or Rook
            actions += self._legal_king_moves(self.wk, 'W')
            actions += self._legal_rook_moves(self.wr, 'W')
        else:
            actions += self._legal_king_moves(self.bk, 'B')
        return actions
    
    def step(self, action):
        """
        Takes action index and applies it. Returns (obs, reward, done, info)
        """
        if self.done:
            raise RuntimeError("Step called on done env")
        from_sq = action // 64
        to_sq = action % 64
        # verify legal
        if action not in self.legal_actions():
            # illegal move chosen: immediate heavy penalty and end episode
            self.done = True
            return self._get_obs(), -100.0, True, {'reason':'illegal_move'}
        # apply
        if self.side == 'W':
            if from_sq == self.wk:
                self.wk = to_sq
            elif from_sq == self.wr:
                self.wr = to_sq
            else:
                # illegal (shouldn't happen)
                self.done = True
                return self._get_obs(), -100.0, True, {'reason':'illegal_from'}
        else:
            # black moves king
            if from_sq == self.bk:
                self.bk = to_sq
            else:
                self.done = True
                return self._get_obs(), -100.0, True, {'reason':'illegal_from_bk'}
        self.move_count += 1
        self._record_position()
        reward = -1.0  # per-move penalty
        # After move, flip side
        self.side = 'B' if self.side=='W' else 'W'
        # Check terminal conditions
        term, term_info = self._check_terminal()
        if term:
            self.done = True
            if term_info == 'mate':
                reward = 100.0
            elif term_info in ('stalemate','repeat','move_limit'):
                reward = -100.0
            return self._get_obs(), reward, True, {'term':term_info}
        # move limit
        if self.move_count >= self.max_moves:
            self.done = True
            return self._get_obs(), -100.0, True, {'term':'move_limit'}
        return self._get_obs(), reward, False, {}
    
    # ----------------------------
    # Move generators & legality
    # ----------------------------
    def _legal_king_moves(self, pos, color):
        moves = []
        r0,c0 = sq_to_rc(pos)
        for dr in (-1,0,1):
            for dc in (-1,0,1):
                if dr==0 and dc==0: continue
                r,c = r0+dr, c0+dc
                if not in_bounds(r,c): continue
                dst = r*8 + c
                # can't capture own piece
                if color=='W' and dst in (self.wk if False else self.wr,): pass
                # kings can't be adjacent
                if color == 'W':
                    # can't move adjacent to black king
                    if king_adjacent(dst, self.bk): continue
                    if dst == self.wr: 
                        # capture rook? Not allowed (rook belongs to same side)
                        continue
                else:
                    if king_adjacent(dst, self.wk): continue
                    # black can't capture rook? Actually black can capture rook if adjacent - but that's a legal move.
                    # We'll allow capturing the rook: if dst == self.wr then black captures rook -> terminal state (but we should avoid positions where rook is capturable easily)
                    pass
                # simulate and ensure not moving into check (i.e., the moving king isn't placed into check)
                if not self._move_causes_check(pos, dst, color):
                    moves.append(pos*64 + dst)
        return moves

    def _legal_rook_moves(self, pos, color):
        moves = []
        r0,c0 = sq_to_rc(pos)
        directions = [(1,0),(-1,0),(0,1),(0,-1)]
        own_king = self.wk if color=='W' else self.bk
        enemy_king = self.bk if color=='W' else self.wk
        for dr,dc in directions:
            r,c = r0+dr, c0+dc
            while in_bounds(r,c):
                dst = rc_to_sq(r,c)
                # can't capture own king
                if dst == own_king:
                    break
                # can't jump over
                if dst == enemy_king:
                    # rook cannot move to enemy king square (would be capture of king -> illegal in chess).
                    break
                # simulate move and ensure not leaving own king in check (for white rook only case)
                if not self._move_causes_check(pos, dst, color):
                    moves.append(pos*64 + dst)
                # if there's a piece there (none other than kings/rook), stop
                # our only other piece on board is own king and enemy king; we've handled them
                r += dr; c += dc
        return moves

    def _is_legal_position(self):
        # kings not adjacent (checked externally)
        if king_adjacent(self.wk, self.bk):
            return False
        # side not currently in check with impossible placements
        # ensure side not to move isn't already in check by impossible means (e.g., rook giving illegal check with kings adjacent)
        return True

    def _move_causes_check(self, from_sq, to_sq, color):
        """
        Simulate move from->to for color and check whether the moved side's king becomes in check (i.e., illegal).
        Returns True if move WOULD cause that (so it's illegal).
        """
        # clone
        wk, wr, bk = self.wk, self.wr, self.bk
        if color == 'W':
            if from_sq == wk:
                wk = to_sq
            elif from_sq == wr:
                wr = to_sq
        else:
            if from_sq == bk:
                bk = to_sq
        # After move, does the opponent attack the moved side's king?
        if color == 'W':
            # can black attack wk? black only has king — king cannot check king unless adjacent -> illegal
            # if bk adjacent to wk -> black attacks wk (illegal)
            if king_adjacent(wk, bk):
                return True
            # black cannot check via rook (black has none)
            return False
        else:
            # can white attack bk? white rook or king might attack bk
            # rook attacks bk along row/col without blocking by wk
            r_wk, c_wk = sq_to_rc(wk)
            r_wr, c_wr = sq_to_rc(wr)
            r_bk, c_bk = sq_to_rc(bk)
            if r_wr == r_bk:
                # is there blocking piece between?
                blocked = False
                step = 1 if c_bk > c_wr else -1
                for c in range(c_wr + step, c_bk, step):
                    if rc_to_sq(r_wr, c) == wk:
                        blocked = True; break
                if not blocked:
                    return True
            if c_wr == c_bk:
                blocked = False
                step = 1 if r_bk > r_wr else -1
                for r in range(r_wr + step, r_bk, step):
                    if rc_to_sq(r, c_wr) == wk:
                        blocked = True; break
                if not blocked:
                    return True
            # king adjacency
            if king_adjacent(wk, bk):
                return True
            return False

    # ----------------------------
    # Terminal checks
    # ----------------------------
    def _check_terminal(self):
        """
        Return (is_terminal, info) where info in {'mate','stalemate','repeat', 'none'}
        """
        # whose turn is it? if it's someone to move and they have no legal moves -> checkmate or stalemate
        legal = self.legal_actions()
        if len(legal) == 0:
            # if side to move is in check -> mate else stalemate
            if self._is_in_check(self.side):
                if self.side == 'B':
                    # black to move and in check -> white delivered check -> white wins
                    return True, 'mate'
                else:
                    return True, 'mate'
            else:
                return True, 'stalemate'
        # repetition detection: simple 3-fold repeat detection
        pos_counts = {}
        for p in self.history:
            key = (p['wk'], p['wr'], p['bk'], p['side'])
            pos_counts[key] = pos_counts.get(key, 0) + 1
            if pos_counts[key] >= 3:
                return True, 'repeat'
        return False, 'none'

    def _is_in_check(self, side):
        # is the side ('W' or 'B') to move in check?
        if side == 'W':
            # can black attack white king? black only has king -> only if adjacent (which is illegal)
            return king_adjacent(self.wk, self.bk)
        else:
            # can white attack black king?
            # rook attacks?
            r_wr, c_wr = sq_to_rc(self.wr)
            r_bk, c_bk = sq_to_rc(self.bk)
            # same row
            if r_wr == r_bk:
                blocked = False
                step = 1 if c_bk > c_wr else -1
                for c in range(c_wr + step, c_bk, step):
                    if rc_to_sq(r_wr, c) == self.wk:
                        blocked = True
                        break
                if not blocked:
                    return True
            if c_wr == c_bk:
                blocked = False
                step = 1 if r_bk > r_wr else -1
                for r in range(r_wr + step, r_bk, step):
                    if rc_to_sq(r, c_wr) == self.wk:
                        blocked = True
                        break
                if not blocked:
                    return True
            # king adjacency
            if king_adjacent(self.wk, self.bk):
                return True
            return False

    def _record_position(self):
        self.history.append({'wk':self.wk,'wr':self.wr,'bk':self.bk,'side':self.side})

    # ----------------------------
    # Utilities
    # ----------------------------
    def render(self):
        print(print_board_from_coords(self.wk, self.wr, self.bk, self.side))
