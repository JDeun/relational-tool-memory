"""R6859. Integrate the actual experiment law only after freezing one-probe responses."""

import numpy as np
import rtm_repair_dualcheck_data as old
import rtm_repair_parity_bound as src
import rtm_repair_parity_policy as fitting
from rtm_repair_dualcheck_score import select_axis

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6859, "score")
LOCK = "d0c7adf37dc2cd672f804bbf2ed212eab21a0cbd0040206e82a74878fdc249a0"
COMMIT = "f1c9a1abd64ce444e873aab27ec71764522371cb"


def hidden(panel):
    rng = np.random.default_rng(src.SEEDS[panel])
    shape = (24, 64)
    laws = old.LAW[panel, rng.integers(2, size=shape)]
    swap = rng.integers(2, size=shape)
    mask = rng.integers(4, size=shape)
    rng.integers(1, 3, size=shape)
    u = rng.random((*shape, 25))[..., :24]
    index = np.arange(4) ^ mask[..., None]
    order = np.where(swap[..., None], (index % 2) * 2 + index // 2, index)
    prob = np.take_along_axis(laws, order, -1)
    original = (u[..., None] >= laws.cumsum(-1)[..., None, :3]).sum(-1)
    history = (order[..., None, :] == original[..., None]).argmax(-1)
    start = rng.integers(4, size=(*shape, 25), dtype=np.uint8)[..., -1]
    return prob, history, start


def measure(policy, ticket, table, truth):
    probe, ans = policy["select"], policy["answers"]
    if (
        probe.shape != (2, 2, 48, 64)
        or ans.shape != (5, 3, *probe.shape, 2)
        or not np.isin(probe, [0, 1]).all()
        or not np.isin(ans, [0, 1]).all()
        or truth.shape != (2, 24, 64, 4)
        or not np.isfinite(truth).all()
        or truth.min() < 0
        or not np.all(table[..., 0] != table[..., 1])
    ):
        raise ValueError("Invalid frozen rule or scoring law")
    np.testing.assert_allclose(truth.sum(-1), 1, rtol=0, atol=1e-12)
    ids = np.unique(table, return_inverse=True)[1].reshape(table.shape)
    law = np.take(truth, ticket, axis=1)[:, None]
    base = old.bits(np.take(policy["start"], ticket, axis=1))[:, None]
    family = (ticket // 4)[:, None]
    r = src.RHO[:, None, None, None, None, None] / 100
    rate = np.zeros(ans.shape[:-1])
    for code in range(4):
        # First choose a transition, then preserve it or flip exactly one axis.
        for reversal, weight in enumerate((1 - r, r / 2, r / 2)):
            active = base ^ old.bits(np.asarray(code ^ reversal, np.uint8))
            raw = ids[family, probe, 1, select_axis(active, probe)]
            observed = (raw == ids[family, probe, 1, 1]).astype(np.uint8) ^ select_axis(
                base, probe
            )
            expected = ids[family, 1 - probe, 2, select_axis(active, 1 - probe)]
            forecast = np.where(observed, ans[..., 1], ans[..., 0]) ^ select_axis(
                base, 1 - probe
            )
            output = ids[family, 1 - probe, 2, forecast]
            rate += weight * law[..., code] * (output == expected)
    # Independent signed expectation for a deterministic answer given either response.
    moment = law @ src.SIGNS
    mu = select_axis(moment, 1 - probe)
    prod = law @ src.SIGNS.prod(-1)
    constant = 1.0 - ans[..., 0].astype(float) - ans[..., 1]
    slope = ans[..., 1].astype(float) - ans[..., 0]
    check = 0.5 + 0.5 * (constant * (1 - r) * mu + slope * (1 - 2 * r) * prod)
    best = 0.5 + 0.5 * np.maximum((1 - r) * abs(mu), abs(1 - 2 * r) * abs(prod))
    np.testing.assert_allclose(check, rate, rtol=0, atol=1e-12)
    if (rate > best + 1e-12).any():
        raise ValueError("Oracle exceeded")
    return {
        "rate": rate,
        "oracle": best[:, 0],
        "maxError": np.asarray(abs(check - rate).max()),
    }


def report():
    if PINS[6858] != LOCK:
        raise ValueError("Policy changed")
    policy = io.load(src.file(6858, "policy"), LOCK)
    data = io.load(old.DEST, PINS[6851])
    truth, h, start = (np.stack(v) for v in zip(hidden(0), hidden(1), strict=True))
    np.testing.assert_array_equal(h, policy["history"])
    np.testing.assert_array_equal(start, policy["start"])
    inputs, table = old.library()
    np.testing.assert_array_equal(data["table"], table)
    np.testing.assert_array_equal(data["inputs"], inputs)
    return {
        "run": 6859,
        "registration": REG,
        "sources": [PINS[n] for n in (6851, 6857, 6858)],
        "commit": COMMIT,
        "freeze": LOCK,
        "models": old.MODELS,
        "methods": fitting.METHODS,
        "layout": "Exact expected match of the unprobed library response by onset probability, estimator, panel, model, ticket and path. Oracle adds true historical distribution and drops estimator. Exposure to the same check is fixed.",
    }, {"truth": truth, **measure(policy, data["ticketPair"], table, truth)}


if __name__ == "__main__":
    io.save(DEST, *report())
