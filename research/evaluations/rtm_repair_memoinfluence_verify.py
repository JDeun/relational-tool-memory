"""R7455. Integrate each language's allocation with the R7443 rank polynomial."""

import numpy as np
import rtm_repair_memoinfluence_policy as p
import rtm_repair_memorecheck_verify as ranks
from rtm_repair_apimemo_relation import features

io, PINS, REG = p.io, p.PINS, p.REG
DEST = p.file(7455, "verify")
_BARS = np.full(3, 0.01)
_EPS = 1e-12


def _vote(margin):
    return 0 if abs(margin) <= _EPS else int(np.sign(margin))


def decisions(d, f):
    """Recover both readers using the recorded probe as the reference world."""
    votes = np.asarray(f["votes"])
    passed = np.asarray(f["passed"])
    phi = np.asarray(d["testPhi"])
    runs = np.asarray(d["runs"])
    if (
        votes.shape != (2, 32, 2, 2, 13)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or runs.shape != (32, 3, 3)
        or phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or phi.shape[-1] == 0
        or phi.dtype.kind != "f"
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Malformed R7447 or R7450 input")

    read = np.empty((2, 32, 2, 2, 2, 2), dtype=np.int8)
    ignore = np.empty((2, 32, 2, 2, 2), dtype=np.int8)
    ignore[..., 0] = votes[..., 10]
    for probe in range(2):
        read[..., probe, probe, 0] = votes[..., probe, 5]
        read[..., 1 - probe, probe, 0] = votes[..., probe, 9]

    sim = np.empty((32, 2, 2))
    for i, (past, check, _) in enumerate(runs):
        a = [features(past[0], value) for value in past[1:]]
        b = [features(check[0], value) for value in check[1:]]
        query = phi[i, 2, 0] - phi[i, 2, 1]
        for probe in range(2):
            # Taking the swapped display into account doubles the single gap.
            second = phi[i, 1, probe] @ query
            ignore[:, i, :, probe, 1] = _vote(2 * second)
            for old in range(2):
                first = phi[i, 0, old] @ query
                read[:, i, :, old, probe, 1] = _vote(first + second)
                sim[i, old, probe] = np.round(a[old] @ b[probe], 12)
    for key in (0, 1):
        np.testing.assert_array_equal(read[..., key, key, 1], votes[..., key, 2])
    return {
        "read": read,
        "ignore": ignore,
        "sim": sim,
        "groups": ranks._GROUPS.copy(),
        "env": ranks._ENV / 20,
        "bars": _BARS.copy(),
        "passed": passed.copy(),
    }


def _language(read, ignore, dissimilar):
    """Integer half-points and hits for one model, language and method."""
    change = abs(read - ignore[:, None, :])
    # A low negative difference wins most-change priority. Ties are shared.
    choices = ranks._ranks(-change)
    selected = np.concatenate(
        (choices[..., :2], dissimilar[..., None], choices[..., 2:]), axis=-1
    )
    points = np.zeros((9, 32, 6), dtype=np.int64)
    hits = np.zeros((9, 32, 4), dtype=np.int64)
    for world, old, probe in np.ndindex(2, 2, 2):
        mass = ranks._mass(world, old, probe)
        full = ranks._RANK * mass[:, None]
        sign = 1 - 2 * world
        keep = read[:, old, probe]
        points[..., 4] += full * (1 + sign * keep)
        points[..., 5] += full * (1 + sign * ignore[:, probe])
        if old != world:
            chosen = mass[:, None, None] * selected[:, :, old, probe]
            hits += chosen
            delta = sign * (read[:, world, probe] - keep)
            points[..., :4] += chosen * delta[:, None]

    points[..., :4] += points[..., 4:5]
    return points, hits


def _valid(rate, passed):
    # Inside the model, compare the first policy with uniform and low similarity.
    diff = rate[..., 0, :1] - rate[..., 0, 1:3]
    omitted = np.stack(
        [np.delete(diff, group, axis=1).mean((0, 1)) for group in range(8)]
    )
    return (
        passed[:, None]
        & (diff.mean((0, 1)) >= _BARS[:2] - _EPS)
        & (diff.mean(1).min(0) >= -_BARS[2] - _EPS)
        & (omitted.min(0) > _EPS)
    )


def rebuild(z):
    """Sum languages after separate rechecks, then normalize the quartet totals."""
    dissimilar = ranks._ranks(z["sim"])[..., 0]
    points = np.zeros((9, 32, 2, 2, 6), dtype=np.int64)
    hits = np.zeros((9, 32, 2, 2, 4), dtype=np.int64)
    for m, method, lang in np.ndindex(2, 2, 2):
        credit, found = _language(
            z["read"][m, :, lang, :, :, method],
            z["ignore"][m, :, lang, :, method],
            dissimilar,
        )
        points[:, :, m, method] += credit
        hits[:, :, m, method] += found
    denom = 2 * ranks._MASS * ranks._RANK
    rate = points[:, ranks._GROUPS].sum(2) / (8 * denom)
    hit = hits[:, ranks._GROUPS].sum(2) / denom
    return {"rate": rate, "hit": hit, "valid": _valid(rate, z["passed"])}


def report():
    import rtm_repair_memoinfluence_score as s

    z = decisions(*p.inputs())
    ranks._check(io.load(p.DEST, PINS[7453]), z)
    y = rebuild(z)
    ranks._check(io.load(s.DEST, PINS[7454]), y)
    return {
        "run": 7455,
        "registration": REG,
        "sources": [PINS[n] for n in (7447, 7450, 7453, 7454)],
        "layout": "Conditional rank polynomials for each language and reader. Verify all observed-key choices, allocation hits, six rates and two primary comparisons per model.",
    }, {"hit": y["hit"], "valid": y["valid"]}


if __name__ == "__main__":
    io.save(DEST, *report())
