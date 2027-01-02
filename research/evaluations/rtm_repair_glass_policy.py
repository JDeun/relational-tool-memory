"""R6991. Freeze independent-channel, erased-channel and direct reader decisions."""

import numpy as np
import rtm_repair_glass_data as src
import rtm_repair_livepair_policy as live

io, PINS = src.io, src.PINS
old = live.past.trust.old
read = old.read
DEST = src.file(6991, "policy")


def paired(run, name):
    n = {"route": 8, "status": 4, "blank": 8}.get(name, 1)
    idx = np.arange(1024)
    other = idx ^ 14
    logits = run[name + "Logits"]
    if logits.shape != (1024 // n, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid selector")
    a, b = logits.astype(float).T
    diff = np.repeat(a - b, n)
    return diff - diff[other]


def evidence(run, name):
    plane = run[name + "Plane"]
    if plane.shape != (1024, 2) or not np.isfinite(plane).all():
        raise ValueError("Missing two write coordinates")
    return np.sign(plane - plane[np.arange(1024) ^ 14]).astype(np.int8)


def predict(run, route, grid):
    modes = ("split", "shared", "signal", "status", "blank", "route")
    difference = np.stack([paired(run, k) for k in modes])
    signed = np.stack([evidence(run, k) for k in modes[:3]])
    lexical = read.vote(old.text.lexical(route.ravel()))
    d, u, z = read.layer.rows(64).T
    exact = np.column_stack([u, u * z])
    i = np.arange(1024)
    index = read.base.unpack(i).astype(int)
    if not np.isfinite(grid).all() or (abs(grid) > 1).any():
        raise ValueError("Invalid path mean")
    out = []
    for h in grid:
        switch = int(h < 0)
        ix = i ^ switch
        adjusted = signed[:, ix].copy()
        damaged = signed[0, ix ^ 1].copy()
        if switch:
            adjusted[..., 1] *= -1
            damaged[:, 1] *= -1
        # SplitExact and sharedExact preserve the internal role and
        # only bypass the two sign reads.
        bits = np.stack(
            [
                *adjusted,
                *([exact] * 6),
                adjusted[0],
                exact,
                exact,
                exact,
                signed[0],
                damaged,
            ]
        )
        delta = difference[:, ix]
        hard = read.vote(delta)
        role = np.stack(
            [
                *hard,
                np.repeat(lexical, 8),
                hard[0],
                hard[1],
                hard[0],
                hard[4],
                hard[5],
                np.zeros_like(u),
                read.vote(difference[0]),
                read.vote(difference[0, ix ^ 1]),
            ]
        )
        strength = role.astype(float)
        strength[9:12] = np.tanh(delta[[0, 4, 5]] / 4)
        score = old.judge(bits, strength, d, h)
        score[12] = u
        score[13] = old.judge(bits[13], strength[13], d, 0)
        out.append((read.vote(score[:, index]), role[:, index], bits[:, index]))
    return tuple(np.stack(x, axis=1) for x in zip(*out, strict=True))


def replay(run, *, weights=None):
    logits = run["physicalLogits"].astype(float)
    plane = run["physicalPlane"]
    if (
        logits.shape != (3, 128, 2)
        or plane.shape != logits.shape
        or run["ordinaryError"].shape != (6,)
    ):
        raise ValueError("Incomplete physical replay")
    margin = logits[..., 0] - logits[..., 1]
    role = read.vote(margin[:, ::2] - margin[:, 1::2])
    if weights is None:
        signs = np.sign(plane[:, ::2] - plane[:, 1::2])
    else:
        x = plane.astype(float)
        signs = np.sign(((x[:, ::2] - x[:, 1::2]) / 2) @ weights)
    choice = read.vote(old.judge(signs, role, run["physicalState"][:, ::2, 0], 1))
    checks = np.array(
        [
            abs(logits[2] - logits[0]).max(),
            abs(plane[2] - plane[0]).max(),
            run["ordinaryError"].max(),
            (run["ordinaryFirst"] != run["ordinaryLast"]).sum(),
            (role[0] != role[2]).sum(),
            (choice[0] != choice[2]).sum(),
            (role[0] != role[1]).sum(),
            (choice[0] != choice[1]).sum(),
        ]
    )
    return choice, role, checks


def report():
    grid = io.load(live.DEST, PINS[6985])["grid"]
    route = io.load(src.DEST, PINS[6988])["route"]
    results = []
    for n, m in enumerate(src.MODELS, 6989):
        run = io.load(src.file(n, m), PINS[n])
        results.append((*predict(run, route, grid), *replay(run)))
    choice, role, bits, physical, tool, checks = (
        np.stack(x) for x in zip(*results, strict=True)
    )
    passed = (checks[:, :3].max(-1) <= 0.002) & (checks[:, 3:6].sum(-1) == 0)
    return {
        "run": 6991,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6985, 6988, 6989, 6990)],
        "methods": src.METHODS,
        "layout": "R6979 layout with 15 methods and the R6985 grid. Role is hard choice even for soft variants. Strong ignores role. Physical steps use split channels before, during and after sign inversion. Checks as R6979 without the key swap.",
    }, {
        "grid": grid,
        "choice": choice,
        "role": role,
        "bits": bits,
        "physicalChoice": physical,
        "physicalRole": tool,
        "checks": checks,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
