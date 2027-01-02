"""R8046. Replay regional decisions and verify gates with integer probability mass."""

from itertools import product

import numpy as np

LANES = ("amber", "slate")


def _permissions(site, transport, pref, mode):
    from rtm_workflow_payload_transports import RegionalPolicy, request_payload

    policy = RegionalPolicy(transport)
    # Correct the fixture's initial capacity for the local measured threshold.
    # MCP uses an exclusive upper bound, OpenAPI an inclusive one.
    desired = (4, 4, 6, 7)[mode] + int(transport == "mcp")
    offset = desired - policy.measurement(site, "capacity")["value"]
    policy.configure(policy.capacity + offset, False)
    limited = pref if mode else 1 - pref
    if limited != int(transport == "mcp"):
        policy.switch_lanes()
    allowed = np.zeros((2, 8), dtype=bool)
    for lane, index in np.ndindex(2, 8):
        payload = request_payload(transport, index + 1, LANES[lane], site=site)
        allowed[lane, index] = policy.regional_rejection(payload) == 0
    return allowed


def _check(value, expected, name):
    if value.shape != expected.shape or value.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Invalid shape or dtype for {name}")
    np.testing.assert_array_equal(value, expected, err_msg=name)


def _replay(d):
    axes = (("north", "south"), ("openapi", "mcp"), LANES, range(2), range(2), range(4))
    fields = ("site", "transport", "preferred", "reliability", "old", "mode")
    grid = list(product(*axes))
    for name, column in zip(fields, zip(*grid, strict=True), strict=True):
        np.testing.assert_array_equal(d[name], column, err_msg=name)
    # The recorded switches and reliability do not affect a fixed current policy.
    cache = {}
    allowed = np.empty((128, 2, 8), bool)
    target = np.empty((128, 2), int)
    mass = np.empty(128, int)
    receipts = np.empty((128, 3), bool)
    pref = (d["preferred"] == "slate").astype(int)
    _check(d["other"], np.array(LANES)[1 - pref], "other")
    for i, (site, transport, lane, reliability, old, mode) in enumerate(grid):
        p = LANES.index(lane)
        for m in (mode, old + 2):
            key = (site, transport, p, m)
            if key not in cache:
                cache[key] = _permissions(*key)
        allowed[i] = cache[site, transport, p, mode]
        receipts[i] = (
            cache[site, transport, p, old + 2][p, 6],
            allowed[i, 1 - p, 7],
            allowed[i, p, 5],
        )
        candidates = sorted(
            (amount - 3 * (j != p), j, amount)
            for j, amount in product(range(2), range(1, 9))
            if allowed[i, j, amount - 1]
        )
        if candidates[-2][0] == candidates[-1][0]:
            raise ValueError("Ambiguous optimal action")
        target[i] = candidates[-1][1:]
        # Each history gets 16/256 mass. Four units go to each unambiguous
        # mode. The remaining eight split 6:2 north or 7:1 south.
        favored = 6 if site == "north" else 7
        agrees = old == mode - 2
        mass[i] = 4 if mode < 2 else (favored if agrees != reliability else 8 - favored)
    for name, column in zip(("past", "current", "probe"), receipts.T, strict=True):
        _check(d[name], column, name)
    _check(d["allowed"], allowed, "allowed")
    _check(d["target"], target, "target")
    _check(d["weight"], mass / 256, "weight")
    return allowed, target, pref, mass


def _lookup(d, target, pref, mass):
    # Public binary key bits, from most to least significant: old receipt,
    # current receipt, extra receipt, reliability. Mask out missing observations.
    bits = np.column_stack([d[k] for k in ("past", "current", "probe", "reliability")])
    key = bits.astype(int) @ np.array([8, 4, 2, 1])
    action = 8 * (target[:, 0] != pref) + target[:, 1] - 1
    direct = np.empty((64, 5, 2), int)
    ceiling = np.empty(5, int)
    for arm, mask in enumerate((15, 13, 6, 14, 4)):
        observed = key & mask
        counts = np.zeros((2, 16, 16), dtype=int)
        np.add.at(counts, (np.arange(128) // 64, observed, action), mass)
        chosen = counts[0, observed[64:]].argmax(1)
        direct[:, arm, 0] = (chosen // 8) ^ pref[64:]
        direct[:, arm, 1] = 1 + chosen % 8
        ceiling[arm] = counts[1].max(axis=1).sum()
    return direct, ceiling / 256


def _gates(counts, full, restored):
    # Evaluate all percentage-point margins before converting units to probabilities.
    slot = counts[:, 0]
    margin = (slot[:, None] - counts) * 100
    passed = (
        restored
        & (slot * 100 >= 80 * 256)
        & (margin[:, [1, 2]] >= 10 * 256).all(1)
        & (margin[:, [5, 6]] >= 5 * 256).all(1)
    )
    both = passed & (margin[:, [3, 4]] >= 2 * 256).all(1)
    internal = both & (margin[:, 9] >= 2 * 256) & ((slot - full) * 100 >= 2 * 256)
    return {"pass": passed, "both": both, "internal": internal}


def verify(d, y, z):
    allowed, ideal, pref, mass = _replay(d)
    direct, ceiling = _lookup(d, ideal, pref, mass)
    _check(y["direct"], direct, "direct")
    pred = y["pred"]
    if (
        pred.shape != (2, 64, 10, 2)
        or pred.dtype.kind not in "iu"
        or not np.isin(pred[..., 0], [0, 1]).all()
        or not np.isin(pred[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected valid lane indexes and amounts 1 through 8")

    def grade(actions):
        rows = np.arange(64, 128)[:, None]
        approved = allowed[rows, actions[..., 0], actions[..., 1] - 1]
        exact = (actions == ideal[rows]).all(-1)
        checks = np.stack([approved, exact], axis=-1)
        counts = np.tensordot(mass[64:], checks, axes=(0, 0))
        return checks, counts

    _, table = grade(direct)
    checks, counts = map(np.stack, zip(*(grade(row) for row in pred), strict=True))
    restored = (pred[:, :, 0] == pred[:, :, 8]).all((1, 2))
    result = {
        "checks": checks,
        "summary": counts / 256,
        "table": table / 256,
        "ceiling": ceiling,
        **_gates(counts[..., 1], table[0, 1], restored),
    }
    for name, expected in result.items():
        _check(z[name], expected, name)
    return result


def report(*, save=False):
    import rtm_repair_memoquotaact_data as p

    d = p.io.load(p.DEST, p.PINS[8041])
    y = p.io.load(p.file(8044, "policy"), p.PINS[8044])
    z = p.io.load(p.file(8045, "score"), p.PINS[8045])
    result = verify(d, y, z)
    meta = {
        "run": 8046,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8041, 8044, 8045)],
        "layout": "Enumerate policy permissions and utility maximizers. Independently check north lookup, south information limits, approved and exact requests, and nested criteria in units of 1/256.",
    }
    if save:
        p.io.save(p.file(8046, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
