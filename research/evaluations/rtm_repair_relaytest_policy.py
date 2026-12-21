"""R6951. Freeze two-order relay, corruption, and analytic controls."""

import numpy as np
import rtm_repair_dispatch_policy as text
import rtm_repair_readback_policy as read
import rtm_repair_relaytest_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6951, "policy")


def two(plane, route):
    if (
        plane.shape != (1024, 2)
        or route.shape != (1024,)
        or not np.isfinite(plane).all()
        or not np.isfinite(route).all()
    ):
        raise ValueError("Bad readings")
    j = np.arange(1024) ^ 12
    return np.sign(plane + plane[j]), (route - route[j]) / 2


def decode(x, params):
    center, scale, w = params
    return (x.astype(float) - center) / scale @ w


def choices(run, params, mean, routes):
    def view(mode, repeat):
        plane = np.repeat(run[mode + "Plane"], repeat, axis=0)
        hidden = np.repeat(decode(run[mode + "Hidden"], params), repeat, axis=0)
        return plane, hidden

    p, h = view("project", 1)
    a, ha = view("add", 1)
    off, ho = view("off", 4)
    blank, hb = view("blank", 8)
    d, u, z = read.layer.rows(64).T
    truth = np.column_stack([u, u * z])
    j = np.arange(len(d)) ^ 1
    primary = two(p, h[:, 2])
    skip = two(off, ho[:, 2])
    empty = two(blank, hb[:, 2])
    route = run["routeLogits"]
    gap = route[:, :, 0] - route[:, :, 1]
    signs = np.sign(gap - gap[:, ::-1])
    lexical = np.sign(text.lexical(routes.ravel()))
    options = [
        primary,
        (np.sign(p), h[:, 2]),
        two(a, ha[:, 2]),
        skip,
        empty,
        two(p[j], h[j, 2]),
        (np.sign(ha[:, :2] - ho[:, :2]), ha[:, 2]),
        (truth, primary[1]),
        (truth, skip[1]),
        (truth, empty[1]),
        (truth, np.repeat(signs.ravel(), 8)),
        (truth, np.repeat(lexical, 8)),
        (np.column_stack([u, np.zeros_like(u)]), np.zeros_like(u)),
    ]
    bits, roles = (np.stack(group) for group in zip(*options, strict=True))
    flat = np.stack([read.combine(d, *values.T, r, mean) for values, r in options])
    flat[-1] = u
    return flat, bits.astype(np.int8), roles


def physical(run, params, mean, flat):
    first = np.arange(64) * 16 + np.arange(64) % 8
    pair = np.column_stack([first, first ^ 12]).ravel()
    ids = np.stack([pair, pair ^ 1, pair])
    target = read.layer.rows(64)[ids]
    np.testing.assert_array_equal(target, run["physicalState"])
    planes = run["physicalPlane"].reshape(3, 64, 2, 2)
    values = decode(run["physicalHidden"], params).reshape(3, 64, 2, 3)
    signed = np.sign(planes.sum(2))
    role = (values[:, :, 0, 2] - values[:, :, 1, 2]) / 2
    score = np.stack(
        [
            read.combine(k[::2, 0], *b.T, r, mean)
            for k, b, r in zip(target, signed, role, strict=True)
        ]
    )
    action = read.vote(score)
    expected = flat[0, ids[:, ::2]]
    error = np.array([abs(x[2] - x[0]).max() for x in (planes, values, score)])
    if run["ordinaryError"].shape != (6,):
        raise ValueError("Missing bypass")
    checks = np.array(
        [
            *error,
            np.sum(action[0] != action[2]),
            run["ordinaryError"].max(),
            np.sum(run["ordinaryFirst"] != run["ordinaryLast"]),
            np.sum(action[0] != action[1]),
            abs(expected - score).max(),
            np.sum(action != read.vote(expected)),
        ]
    )
    return checks, score


def report():
    data = io.load(src.DEST, PINS[6948])
    probe = io.load(read.DEST, PINS[6942])
    results = []
    for n, m in enumerate(src.MODELS, 6949):
        run = io.load(src.file(n, m), PINS[n])
        params = tuple(probe[m + key] for key in ("Center", "Scale", "Weight"))
        flat, bits, role = choices(run, params, data["mean"], data["route"])
        checks, physical_score = physical(run, params, data["mean"], flat)
        result = np.stack([read.base.unpack(s) for s in flat])
        results.append((result, bits, role, checks, physical_score))
    score, bits, role, checks, physical_score = (
        np.stack(group) for group in zip(*results, strict=True)
    )
    if score.shape != (2, 13, 2, 2, 2, 64, 2) or not all(
        np.isfinite(t).all() for t in (score, role, checks)
    ):
        raise ValueError("Invalid predictions")
    passed = (checks[:, [0, 1, 2, 4]].max(-1) <= 0.002) & (
        checks[:, [3, 5]].sum(-1) == 0
    )
    return {
        "run": 6951,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6942, 6948, 6949, 6950)],
        "methods": src.METHODS,
        "layout": "R6936 predictions with all 13 actions used. Flat bits and role per R6942. Strong-only v and role marked 0. Checks: restoration errors (plane, head, final), restored changes, bypass error and changes, damaged choices, batched discrepancy and changes.",
    }, {
        "score": score,
        "choice": read.vote(score),
        "sign": bits,
        "route": role,
        "checks": checks,
        "physical": physical_score,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
