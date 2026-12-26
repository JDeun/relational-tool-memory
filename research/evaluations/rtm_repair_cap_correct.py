"""R6237. Replay one corrupted purchased observation under the chosen retention rule."""

import numpy as np
import rtm_repair_cap_challenge as challenge

grid = challenge.grid
io = grid.io
PINS = grid.PINS
DEST = grid.data.file(6237, "cap-correct")
SEED = 623301


def simulate(rows, tool, seen, draw, tr, score):
    slot = np.full(3, 64, int)
    state = [slot.copy()]
    for r, j, obs, u in zip(rows, tool, seen, draw, strict=True):
        ix = (obs + 1, r, slot[j])
        slot[j] = tr[0][ix] + int(u < tr[1][ix])
        state.append(slot.copy())
    state = np.stack(state)
    mode = np.sign(state[:-1][np.arange(len(rows)), tool] - 64) + 1
    return state, score[:, :, mode, rows]


def history(rng, a, x, z, pre, window, tr, idx):
    j = max(0, a["params"][idx, 0])
    tool = np.tile(np.arange(3), 64)
    start = challenge.WINDOWS[window][0]
    world = a["world"][window, idx].reshape(-1)
    paid = a["inspect"][idx].reshape(-1)
    first = np.flatnonzero(paid & (tool == j) & (np.arange(len(tool)) >= 3 * start))[0]
    rows = np.empty(len(tool), int)
    seen = np.full(len(tool), -1, int)
    for group, d in np.ndindex(3, 2):
        use = np.flatnonzero((tool == group) & (world == d))
        ids = np.flatnonzero(z[pre + "_tool"] == group)
        w = z[pre + "_w"][ids]
        mass = w[:, ::-1] if d else w
        r, f, b = np.unravel_index(
            rng.choice(w.size, len(use), p=mass.ravel()), w.shape
        )
        rows[use] = ids[r]
        seen[use] = np.where(paid[use], z["probe"][group, f] != b, -1)
    draw = rng.random(len(tool))

    def replay():
        return simulate(rows, tool, seen, draw, tr, x[pre + "_score"])

    before, score = replay()
    seen[first] ^= 1
    broken, changed = replay()
    seen[first] ^= 1
    restored, final = replay()
    np.testing.assert_array_equal(restored, before)
    np.testing.assert_array_equal(final, score)
    np.testing.assert_array_equal(
        before[:, np.arange(3) != j], broken[:, np.arange(3) != j]
    )
    untouched = (tool != j) | (np.arange(len(rows)) <= first)
    np.testing.assert_array_equal(score[..., untouched], changed[..., untouched])
    return {
        "row": rows,
        "seen": seen,
        "draw": draw,
        "edit": first,
        "state": before,
        "broken": broken,
        "score": score,
        "changed": changed,
        "restored": restored,
    }


def report():
    a = io.load(challenge.DEST, PINS[6235])
    x, z = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6226, grid.kernel.policy), (6227, grid.kernel.actions))
    ]
    rng = np.random.default_rng(SEED)
    out = {}
    h, b = a["pick"]
    for pre in grid.data.COHORTS:
        low, part = grid.kernel.process.transfers(grid.kernel.GRID, x[pre + "_p"], h)
        target = np.clip(low + part, b, 128 - b)
        tr = target.astype(int), target % 1
        logs = [history(rng, a, x, z, pre, w, tr, i) for w, i in np.ndindex(2, 32)]
        for k in logs[0]:
            out[pre + "_" + k] = np.stack([s[k] for s in logs])
    return {
        "run": 6237,
        "registration": grid.REG,
        "seed": SEED,
        "selection": challenge.FROZEN,
        "sources": [PINS[n] for n in (6235, 6226, 6227)],
        "layout": "Flattened timing and scenario, then request. Slot histories include terminal state. Logits are selected from the measured three modes using the pre-request state. First purchase on the affected tool after onset is reversed and restored.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
