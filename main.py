"""Exact fastest solver for the 4x4 sliding puzzle (15-puzzle).

Method
------
Iterative-deepening A* (IDA*) guided by additive (disjoint) pattern
databases.  The 15 tiles are split into three groups of five in three
different ways (three partitions).  For one partition, each group's table
gives, for every arrangement of its five tiles, a lower bound on the
number of moves of those tiles needed to bring them home: it is the
exact abstract distance (blank abstracted away by taking the minimum
over all blank cells) of the disjoint pattern database for that group.
The three group bounds of a partition add up to an admissible bound
(every move moves a tile of exactly one group), and the maximum over
the three partitions is admissible too.  IDA* only stops once a board
with bound equal to the solution length is reached, so every answer is
proven optimal by the search itself; no guess, beam or weighted bound
is used anywhere.

Tables
------
tables.txt holds the nine group tables (three partitions x three
groups), each indexed by the packed positions of its five tiles
(4 bits per tile, 2**20 entries).  Stored per entry is half the excess
of the table bound over the group's Manhattan distance, which is always
even and fits in a nibble; the nine nibble tables are concatenated,
zlib-compressed and base64-encoded as text.  They are unpacked once per
run.  A transposition table per IDA* iteration prunes boards already
reached with no more moves in that iteration.
"""

import base64
import zlib
import os
import sys

sys.setrecursionlimit(10000)

# Three partitions of the 15 tiles into groups of five.
# Tile order inside a group is the slot order of its packed table index
# (chosen so the stored tables compress well); groups are the same sets
# as {1,5,9,10,13}/{2,3,4,6,7}/{8,11,12,14,15}, etc.
PARTS = (
    ((13, 1, 5, 9, 10), (7, 2, 3, 4, 6), (15, 8, 11, 12, 14)),
    ((10, 1, 5, 6, 9), (8, 2, 3, 4, 7), (15, 11, 12, 13, 14)),
    ((6, 1, 2, 3, 4), (14, 5, 9, 10, 13), (15, 7, 8, 11, 12)),
)
GROUPS = tuple(group for part in PARTS for group in part)

# Neighbour cells of each cell.
NB = []
for _cell in range(16):
    _row, _col = divmod(_cell, 4)
    _ns = []
    if _row > 0:
        _ns.append((_cell - 4, _cell * 16 + _cell - 4))
    if _row < 3:
        _ns.append((_cell + 4, _cell * 16 + _cell + 4))
    if _col > 0:
        _ns.append((_cell - 1, _cell * 16 + _cell - 1))
    if _col < 3:
        _ns.append((_cell + 1, _cell * 16 + _cell + 1))
    NB.append(tuple(_ns))
NB = tuple(NB)

# TILE_INFO[tile] = (group, shift) in each of the three partitions;
# shift is the bit position of the tile inside its group's packed index.
TILE_INFO = [None] * 16
for _tile in range(1, 16):
    _info = []
    for _pi, _part in enumerate(PARTS):
        for _gi, _group in enumerate(_part):
            if _tile in _group:
                _info.append(_pi * 3 + _gi)
                _info.append(4 * _group.index(_tile))
    TILE_INFO[_tile] = tuple(_info)
TILE_INFO = tuple(TILE_INFO)

# MANH_DELTA[tile][blank * 16 + cell]: change in total Manhattan
# distance when `tile` slides from `cell` into the blank at `blank`.
MANH_DELTA = [[0] * 256 for _ in range(16)]
for _tile in range(1, 16):
    _gr, _gc = divmod(_tile - 1, 4)
    _dist = [abs(c // 4 - _gr) + abs(c % 4 - _gc) for c in range(16)]
    for _blank in range(16):
        for _cell in range(16):
            MANH_DELTA[_tile][_blank * 16 + _cell] = _dist[_blank] - _dist[_cell]
MANH_DELTA = tuple(tuple(row) for row in MANH_DELTA)
MANH_DIST = tuple(
    tuple(abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4) for c in range(16))
    if t else (0,) * 16
    for t in range(16)
)

_LOW = bytes(2 * (i & 15) for i in range(256))
_HIGH = bytes(2 * (i >> 4) for i in range(256))


def load_tables():
    """Unpack the nine nibble tables into byte tables (one byte/entry)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
    tables = []
    half = 1 << 19  # bytes per nibble table; 2**20 entries
    for i in range(9):
        chunk = raw[i * half:(i + 1) * half]
        table = bytearray(1 << 20)
        table[0::2] = chunk.translate(_LOW)
        table[1::2] = chunk.translate(_HIGH)
        tables.append(table)
    return tables


TABLES = load_tables()


def solve(board):
    """Fewest moves solving `board` (list of 16 ints, 0 = blank)."""
    board = list(board)
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    blank = pos[0]
    packed = [0] * 9
    vals = [0] * 9
    for gi, group in enumerate(GROUPS):
        pk = 0
        for slot, t in enumerate(group):
            pk |= pos[t] << (4 * slot)
        packed[gi] = pk
        vals[gi] = TABLES[gi][pk]
    # Per partition: sum of stored excesses (twice the stored nibble).
    # The partition bound is manh + that sum; heuristic is the max.
    sums = [vals[0] + vals[1] + vals[2],
            vals[3] + vals[4] + vals[5],
            vals[6] + vals[7] + vals[8]]
    manh = sum(MANH_DIST[t][pos[t]] for t in range(1, 16))
    h0 = manh + max(sums)
    if h0 == 0:
        return 0
    # Transposition-table key: tile positions packed in tile order,
    # blank position in the top nibble.
    state = blank << 60
    for t in range(1, 16):
        state |= pos[t] << (4 * (t - 1))

    bound = h0
    result = [None]
    next_bound = [999]
    tt = {}
    tables = TABLES
    tile_info = TILE_INFO
    manh_delta = MANH_DELTA
    neighbours = NB
    tt_get = tt.get

    def dfs(blank, g, h, prev, state, manh):
        if h == 0:
            result[0] = g
            return True
        key = state | (prev << 64)
        if tt_get(key, 999) <= g:
            return False
        tt[key] = g
        ng = g + 1
        s0, s1, s2 = sums
        children = []
        for cell, offset in neighbours[blank]:
            if cell == prev:
                continue
            tile = board[cell]
            gi0, sh0, gi1, sh1, gi2, sh2 = tile_info[tile]
            d = blank - cell
            pk0 = packed[gi0] + (d << sh0)
            pk1 = packed[gi1] + (d << sh1)
            pk2 = packed[gi2] + (d << sh2)
            nv0 = tables[gi0][pk0]
            nv1 = tables[gi1][pk1]
            nv2 = tables[gi2][pk2]
            ns0 = s0 - vals[gi0] + nv0
            ns1 = s1 - vals[gi1] + nv1
            ns2 = s2 - vals[gi2] + nv2
            nmanh = manh + manh_delta[tile][offset]
            best = ns0
            if ns1 > best:
                best = ns1
            if ns2 > best:
                best = ns2
            nh = nmanh + best
            f = ng + nh
            if f > bound:
                if f < next_bound[0]:
                    next_bound[0] = f
                continue
            children.append((nh, cell, tile, gi0, pk0, nv0, gi1, pk1, nv1,
                             gi2, pk2, nv2, ns0, ns1, ns2, nmanh))
        children.sort()
        for (nh, cell, tile, gi0, pk0, nv0, gi1, pk1, nv1,
             gi2, pk2, nv2, ns0, ns1, ns2, nmanh) in children:
            board[blank] = tile
            board[cell] = 0
            opk0, ov0 = packed[gi0], vals[gi0]
            opk1, ov1 = packed[gi1], vals[gi1]
            opk2, ov2 = packed[gi2], vals[gi2]
            packed[gi0] = pk0
            vals[gi0] = nv0
            packed[gi1] = pk1
            vals[gi1] = nv1
            packed[gi2] = pk2
            vals[gi2] = nv2
            sums[0] = ns0
            sums[1] = ns1
            sums[2] = ns2
            dd = blank ^ cell
            nstate = state ^ (dd << (4 * (tile - 1))) ^ (dd << 60)
            if dfs(cell, ng, nh, blank, nstate, nmanh):
                return True
            packed[gi0] = opk0
            vals[gi0] = ov0
            packed[gi1] = opk1
            vals[gi1] = ov1
            packed[gi2] = opk2
            vals[gi2] = ov2
            sums[0] = s0
            sums[1] = s1
            sums[2] = s2
            board[blank] = 0
            board[cell] = tile
        return False

    while result[0] is None:
        next_bound[0] = 999
        tt.clear()
        dfs(blank, 0, h0, blank, state, manh)
        if result[0] is None:
            bound = next_bound[0]
    return result[0]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
