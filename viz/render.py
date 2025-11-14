# viz/render.py
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.utils import print_board_from_coords, sq_to_rc

def pretty_render(obs):
    wk = obs['wk']; wr = obs['wr']; bk = obs['bk']
    print(print_board_from_coords(wk, wr, bk, 'W' if obs['side']==1.0 else 'B'))
