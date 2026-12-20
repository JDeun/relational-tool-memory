"""R6230. Corrupt one observed receipt, repair it, and replay all affected scores."""

import numpy as np
import rtm_repair_fresh_ledger as ledger
import rtm_repair_fresh_path as path

kernel = path.kernel
data = path.data
io = data.io
PINS = data.PINS
DEST = data.file(6230, "fresh-correct")
SEED = 622302
SUPPLEMENT = "43b49b4f5a7a01a159b043beb2c06d420e65d4e2"


def sampled(rng, z, pre, i):
    tool = np.tile(np.arange(3), 64)
    seen = np.full(len(tool), -1, dtype=np.int8)
    row = np.empty(len(tool), int)
    for j in range(3):
        ids = np.flatnonzero(z[pre + "_tool"] == j)
        for d in (0, 1):
            w = z[pre + "_w"][ids]
            weights = w[:, ::-1] if d else w
            times = np.flatnonzero(z["world"][i, :, j] == d)
            draw = rng.choice(weights.size, len(times), p=weights.ravel())
            k, fault, flip = np.unravel_index(draw, weights.shape)
            idx = 3 * times + j
            row[idx] = ids[k]
            obs = z["probe"][j, fault] != flip
            seen[idx] = np.where(z["inspect"][i, times, j], obs, -1)
    group = max(0, z["params"][i, 0])
    target = np.flatnonzero(
        (seen != -1) & (tool == group) & (np.arange(len(tool)) >= 48)
    )[0]
    return row, tool, seen, rng.random(len(tool)), target


def replay(x, pre, row, tool, seen, draw, target):
    forecast = x[pre + "_p"][row]

    def evaluate(observed):
        before, last = ledger.replay(tool, forecast, observed, draw)
        k = before[np.arange(len(row)), tool]
        modes = np.sign(k - 64) + 1
        return np.vstack((before, last)), x[pre + "_score"][:, :, modes, row]

    state, score = evaluate(seen)
    edit = seen.copy()
    edit[target] ^= 1
    damaged, changed = evaluate(edit)
    edit[target] ^= 1
    restored, original = evaluate(edit)
    for first, second in ((state, restored), (score, original)):
        np.testing.assert_array_equal(first, second)
    other = np.arange(3) != tool[target]
    np.testing.assert_array_equal(state[:, other], damaged[:, other])
    np.testing.assert_array_equal(state[: target + 1], damaged[: target + 1])
    stable = (tool != tool[target]) | (np.arange(len(tool)) <= target)
    np.testing.assert_array_equal(score[..., stable], changed[..., stable])
    return {
        "row": row,
        "tool": tool,
        "seen": seen,
        "draw": draw,
        "target": target,
        "before": state,
        "damaged": damaged,
        "score": score,
        "changed": changed,
        "restored": restored,
    }


def report():
    x = io.load(kernel.policy.DEST, PINS[6226])
    z = io.load(kernel.actions.DEST, PINS[6227])
    out = {}
    rng = np.random.default_rng(SEED)
    for pre in data.COHORTS:
        logs = [
            replay(x, pre, *sampled(rng, z, pre, i)) for i in range(len(z["params"]))
        ]
        for k in logs[0]:
            out[pre + "_" + k] = np.stack([row[k] for row in logs])
    return {
        "run": 6230,
        "registration": data.REG,
        "supplement": SUPPLEMENT,
        "sources": [PINS[6226], PINS[6227]],
        "seed": SEED,
        "layout": "One ledger per timing condition. State arrays include the terminal state. Scores use the measured sign-specific frozen model read, by timing, seed, model and request. Changed uses one flipped purchase. No resampling after corruption.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
