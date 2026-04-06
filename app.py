from flask import Flask, render_template, jsonify, request
import random, hashlib, json

app = Flask(__name__)

# ── Fleet definition ───────────────────────────────────────────────────────
# 4x size-1, 3x size-2, 2x size-3, 1x size-4
FLEET = [1,1,1,1, 2,2,2, 3,3, 4]
ROWS = 10   # A=0 ... J=9
COLS = 10   # 1=0 ... 10=9

def cell(r, c):
    return r * COLS + c   # 0..99

def neighbors(r, c):
    """All 8 surrounding cells (including diagonals) within bounds."""
    result = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                result.append((nr, nc))
    return result

def ship_cells(r, c, size, horizontal):
    """All cells occupied by a ship placement."""
    if horizontal:
        if c + size > COLS: return None
        return [(r, c + i) for i in range(size)]
    else:
        if r + size > ROWS: return None
        return [(r + i, c) for i in range(size)]

def buffer_zone(cells):
    """All cells in the 1-cell buffer around a ship (not including the ship itself)."""
    ship_set = set(cells)
    buf = set()
    for (r, c) in cells:
        for (nr, nc) in neighbors(r, c):
            if (nr, nc) not in ship_set:
                buf.add((nr, nc))
    return buf

def try_place_ship(size, forbidden, ship_set, rng=None):
    """
    Try to place one ship randomly avoiding forbidden cells and existing ship buffers.
    Returns list of (r,c) cells or None.
    """
    if rng is None: rng = random
    directions = [True, False]
    rng.shuffle(directions)
    starts = [(r, c) for r in range(ROWS) for c in range(COLS)]
    rng.shuffle(starts)
    for horiz in directions:
        for (r, c) in starts:
            cells = ship_cells(r, c, size, horiz)
            if cells is None:
                continue
            if any((nr, nc) in forbidden for (nr, nc) in cells):
                continue
            # Check no adjacent to existing ships
            buf = buffer_zone(cells)
            if any((nr, nc) in ship_set for (nr, nc) in buf):
                continue
            return cells
    return None

def random_placement(remaining_fleet, known_empty, known_hits, rng=None):
    """
    Generate one valid random placement of remaining_fleet.
    Ships must:
      - Not cover known_empty cells
      - Cover at least zero known_hits (we don't force hits, just avoid empty)
      - Not be adjacent to each other
    Returns list of ship cell lists, or None if failed.
    """
    if rng is None: rng = random
    forbidden = set(known_empty)
    ship_set = set()   # all cells covered by placed ships so far
    placement = []

    sizes = list(remaining_fleet)
    rng.shuffle(sizes)

    for size in sizes:
        cells = try_place_ship(size, forbidden, ship_set, rng)
        if cells is None:
            return None
        for rc in cells:
            ship_set.add(rc)
            forbidden.add(rc)
        placement.append(cells)

    return placement

def state_seed(state):
    """Deterministic seed from game state so same state always gives same recommendation."""
    key = json.dumps(state, sort_keys=True)
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)

def compute_probability(state, samples=2000):
    """
    Monte Carlo probability heatmap.
    state = {
        'hits': [(r,c), ...],          # confirmed hits, not yet sunk
        'misses': [(r,c), ...],         # confirmed misses
        'sunk': [[(r,c),...], ...],     # list of sunk ship cell lists
        'remaining_fleet': [int, ...]   # sizes of ships still alive
    }
    Returns: {cell_index: probability 0..100}
    """
    hits = set(map(tuple, state['hits']))
    misses = set(map(tuple, state['misses']))
    sunk_cells = set()
    sunk_buffers = set()
    for ship in state['sunk']:
        sc = [tuple(x) for x in ship]
        sunk_cells.update(sc)
        sunk_buffers.update(buffer_zone(sc))

    # known empty = misses + sunk ship cells + sunk buffer zones
    known_empty = misses | sunk_cells | sunk_buffers

    remaining = state['remaining_fleet']
    if not remaining:
        return {}

    rng = random.Random(state_seed(state))
    counts = [0] * (ROWS * COLS)
    valid = 0

    for _ in range(samples):
        placement = random_placement(remaining, known_empty, hits, rng)
        if placement is None:
            continue

        # Check all unsunk hits are covered by this placement
        placed_cells = set()
        for ship in placement:
            for rc in ship:
                placed_cells.add(tuple(rc))

        if not hits.issubset(placed_cells):
            continue

        valid += 1
        for ship in placement:
            for (r, c) in ship:
                counts[cell(r, c)] += 1

    if valid == 0:
        return {}

    result = {}
    for r in range(ROWS):
        for c in range(COLS):
            idx = cell(r, c)
            if counts[idx] > 0:
                result[idx] = round(counts[idx] / valid * 100)

    return result

def best_shot(state):
    """
    Return the recommended next cell to shoot.
    If there are unsunk hits, ONLY consider adjacent cells to those hits.
    Otherwise use probability heatmap.
    """
    hits = set(map(tuple, state['hits']))
    misses = set(map(tuple, state['misses']))
    sunk_cells = set()
    sunk_buffers = set()
    for ship in state['sunk']:
        sc = [tuple(x) for x in ship]
        sunk_cells.update(sc)
        sunk_buffers.update(buffer_zone(sc))

    already_shot = hits | misses | sunk_cells | sunk_buffers

    probs = compute_probability(state)

    if hits:
        # Focus: only adjacent (horizontal/vertical) to existing hits
        adjacent = set()
        for (r, c) in hits:
            for (dr, dc) in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    if (nr, nc) not in already_shot:
                        adjacent.add((nr, nc))

        # If we have hit pattern (2+ collinear hits), narrow further
        if len(hits) >= 2:
            rs = sorted(set(r for r, c in hits))
            cs = sorted(set(c for r, c in hits))
            if len(rs) == 1:  # horizontal run
                r = rs[0]
                min_c, max_c = min(cs), max(cs)
                # extend left or right only
                ends = set()
                if min_c - 1 >= 0 and (r, min_c - 1) not in already_shot:
                    ends.add((r, min_c - 1))
                if max_c + 1 < COLS and (r, max_c + 1) not in already_shot:
                    ends.add((r, max_c + 1))
                if ends:
                    adjacent = ends
            elif len(cs) == 1:  # vertical run
                c = cs[0]
                min_r, max_r = min(rs), max(rs)
                ends = set()
                if min_r - 1 >= 0 and (min_r - 1, c) not in already_shot:
                    ends.add((min_r - 1, c))
                if max_r + 1 < ROWS and (max_r + 1, c) not in already_shot:
                    ends.add((max_r + 1, c))
                if ends:
                    adjacent = ends

        if adjacent:
            best = max(adjacent, key=lambda rc: probs.get(cell(rc[0], rc[1]), 0))
            return {'r': best[0], 'c': best[1], 'focused': True, 'prob': probs.get(cell(best[0], best[1]), 0)}

    # No unsunk hits — pick highest probability cell
    if not probs:
        return None

    # Exclude already shot
    candidates = {idx: p for idx, p in probs.items()
                  if (idx // COLS, idx % COLS) not in already_shot}

    if not candidates:
        return None

    best_idx = max(candidates, key=lambda i: candidates[i])
    r, c = best_idx // COLS, best_idx % COLS
    return {'r': r, 'c': c, 'focused': False, 'prob': candidates[best_idx]}

# ── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/heatmap', methods=['POST'])
def heatmap():
    state = request.json
    probs = compute_probability(state, samples=1500)
    rec = best_shot(state)
    return jsonify({'probs': probs, 'recommendation': rec})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5009, debug=False)
