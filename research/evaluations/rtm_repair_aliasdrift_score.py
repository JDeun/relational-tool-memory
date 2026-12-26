"""R7046. Join a prefix occupancy to the cost of the opposite future regime."""

import numpy as np
import rtm_repair_aliasaudit_score as baseline
import rtm_repair_aliasdrift_policy as src

io, PINS = src.io, src.PINS
N = src.N
DEST = src.file(7046, "score")
LOCK = "e2dca80c045a124ef9ab8da1285a7d32c246dba18cbc13e355ccc7a19b817c1d"
COMMIT = "644f6fb9ae8577156290c8315ae77fed6697f8ec"


def boundaries(buy, to, initial, period=None):
    """One sequence of expected costs for every possible change boundary."""
    if (
        buy.ndim != 2
        or buy.shape[0] != N
        or buy.dtype.kind != "b"
        or to.shape != (buy.shape[1], 3)
    ):
        raise ValueError("Invalid decision or successor table")
    size = buy.shape[1]
    if (
        not 0 <= initial < size
        or to.dtype.kind not in "iu"
        or (to < 0).any()
        or (to >= size).any()
    ):
        raise ValueError("Missing transition")
    results = np.zeros((2, N + 1, 2))
    probabilities = src.old.conditional(np.array([0.01, 0.30]))
    for start, now in enumerate(probabilities):
        after = probabilities[1 - start]
        # p(t) is computed without any knowledge of the later switch.
        state = np.zeros((N + 1, size))
        state[0, initial] = 1
        for t in range(N):
            inspected = src.old.AGREE * buy[t]
            rest = 1 - inspected
            weights = (
                np.stack([rest, inspected * (1 - now), inspected * now], axis=1)
                * state[t, :, None]
            )
            if period and (t + 1) % period == 0:
                state[t + 1, initial] = weights.sum()
            else:
                state[t + 1] = np.bincount(
                    to.ravel(), weights=weights.ravel(), minlength=size
                )
        np.testing.assert_allclose(state.sum(1), 1, atol=1e-12, rtol=0)
        skip = src.old.AGREE * (~buy)
        skipped = (skip * state[:-1]).sum(1)
        prefix = np.column_stack([1 - skipped, now * skipped]).cumsum(0)
        results[start, 1:] = prefix
        suffix = np.zeros((size, 2))
        for t in range(N - 1, -1, -1):
            if period and (t + 1) % period == 0:
                suffix[:] = suffix[initial].copy()
            paid = src.old.AGREE * buy[t, :, None]
            future = (1 - paid) * suffix[to[:, 0]] + paid * (
                (1 - after) * suffix[to[:, 1]] + after * suffix[to[:, 2]]
            )
            suffix = future + np.column_stack([1 - skip[t], after * skip[t]])
            results[start, t] += state[t] @ suffix
    return results / N


def replay(active, prior):
    n, k = np.indices((N + 1, N + 1)).reshape(2, -1)
    stay = n * (N + 1) + k
    # Impossible states (including a full history before the last decision)
    # default to self transitions.
    to = np.stack(
        [
            stay,
            np.where(n < N, stay + N + 1, stay),
            np.where((n < N) & (k < N), stay + N + 2, stay),
        ],
        1,
    )
    past = prior["buy"].reshape(N, -1)
    grid = boundaries(active["buy"], active["next"], src.GRID // 2)
    long = boundaries(past, to, 0)
    resets = boundaries(past[48 + np.arange(N) % 16], to, 0, 16)
    all_calls = np.broadcast_to([1.0, 0.0], grid.shape)
    values = np.stack([grid, long, resets, all_calls], 2)
    calls = values[..., 0]
    miss = values[..., 1]
    return {"calls": calls, "miss": miss, "risk": miss + src.old.FEE * calls}


def compare(out, choice, index):
    risk = out["risk"][:, 1:-1]
    avg = risk.mean((0, 1))
    curves = risk.mean(0)
    phase = np.arange(1, N) % 16 == 0
    delta = avg[1:].min() - avg[0]
    wins = (curves[:, 0] < curves[:, 1:].min(1) - 1e-12).sum()
    calls = out["calls"][:, 1:-1, 0].mean()
    p = (calls - (1 - src.old.AGREE)) / src.old.AGREE
    # Both directions have equal weight at each boundary, hence exactly
    # half the requests are in each regime for the fixed-rate comparator.
    miss = (1 - calls) * src.old.conditional(np.array([0.01, 0.30])).mean()
    fixed = baseline.rates(np.full((1, 1, 1), miss), choice, index)[0, 0]
    rate = out["rate"][:, 1:-1, 0].mean((0, 1))
    gain = (rate[:, 0] - fixed[:, 0]).mean(1)
    return {
        "riskGain": np.asarray(delta),
        "wins": np.asarray(wins),
        "accepted": np.asarray(delta >= 0.002 - 1e-12 and wins >= 42),
        "aligned": np.stack([curves[phase].mean(0), curves[~phase].mean(0)]),
        "fixedProbability": np.asarray(p),
        "fixedRisk": np.asarray(miss + src.old.FEE * calls),
        "fixedRate": fixed,
        "ticketGain": gain,
        "ticketPass": np.asarray((gain >= 0.005 - 1e-12).all()),
    }


def report():
    if PINS[7045] != LOCK:
        raise ValueError("Changed audit policy")
    active = io.load(src.DEST, LOCK)
    prior = io.load(src.old.DEST, PINS[7042])
    data = io.load(src.old.panel.DEST, PINS[7036])
    frozen = io.load(baseline.read.DEST, PINS[7039])
    out = replay(active, prior)
    # Compare the steady and exactly aligned cases with historical results.
    last = io.load(baseline.DEST, PINS[7043])
    for key in ("risk", "miss", "calls"):
        for t, rows in ((64, [0, 1]), (32, [6, 7])):
            expected = last[key][rows][:, [0, 4, 2]].mean(-1)
            np.testing.assert_allclose(out[key][:, t, 1:], expected, atol=1e-12, rtol=0)
    args = frozen["choice"], data["index"]
    scores = baseline.rates(out["miss"].reshape(-1, 4, 1), *args)
    out["rate"] = scores.reshape(2, 65, 4, 2, 7, 64)
    out.update(compare(out, *args))
    return {
        "run": 7046,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7039, 7042, 7043, 7045)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": baseline.read.METHODS,
        "rules": src.RULES,
        "layout": "Initial low or high, number of initial steps 0-64, rule. Rate adds model, reader and ticket. Wins compare the direction-averaged risk at each nontrivial boundary with the best alternative there. Alignment rows use 16,32,48 and the other 60 boundaries.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
