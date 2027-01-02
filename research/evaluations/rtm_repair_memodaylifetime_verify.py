"""R8866. Independently reconstruct chronological decisions and lifetime costs."""

from fractions import Fraction
from math import fsum

import numpy as np
import rtm_repair_memodaylifetime_data as data
import rtm_repair_memodaynotice_data as prior
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency, _percentile

eq = np.testing.assert_array_equal
SHAPE = (6, 64, 4)


def check_inputs(obs, ep, truth):
    old, extra = prior.read(8853), prior.read(8854)
    for k in ("questions", "reports", "display"):
        eq(obs[k], old[k], err_msg=k)
    eq(ep["choice"], extra["choice"])
    for key, seed, size, n in (("sequence", 886001, 4, 64), ("order", 886002, 6, 8)):
        rng = np.random.default_rng(seed)
        eq(ep[key], np.stack([rng.permutation(size) for _ in range(n)]), err_msg=key)
    _check(ep["choice"], (64,), "choice", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    _check(truth["truth"], (64, 4, 2), "truth", codes=2)
    eq(truth["target"], truth["truth"][np.arange(64), :, truth["source"]])
    pairs = truth["truth"] @ np.array([2, 1])
    eq(np.sort(pairs, axis=1), np.tile(np.arange(4), (64, 1)))


def check_work(raw):
    """Audit retained prefixes and the extra prefix evaluated in fused mode."""
    for name in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "baseBytes",
        "reserved",
        "tokens",
        "forwards",
        "cacheBytes",
        "storageBytes",
    ):
        arr = raw[name]
        eq(arr.shape, SHAPE, err_msg=name)
        if not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError(f"Invalid {name}")
        if name not in ("wallMs", "cpuMs") and arr.dtype.kind not in "iu":
            raise ValueError(f"Noninteger {name}")
    if (raw["wallMs"] <= 0).any() or (raw["tokens"] <= 0).any():
        raise ValueError("Missing request cost")
    eq(
        raw["baseBytes"],
        np.broadcast_to(raw["baseBytes"][:, :, :1], SHAPE),
        err_msg="baseBytes",
    )
    forwards = np.ones(SHAPE, dtype=np.int64)
    forwards[1] += 1
    forwards[2:5, :, 0] += 1
    eq(raw["forwards"], forwards, err_msg="forwards")
    for k in ("cacheBytes", "storageBytes"):
        eq(raw[k][[0, 5]], 0, err_msg=k)
    cache = raw["cacheBytes"]
    if (cache[1] == 0).any():
        raise ValueError("Missing prefix cache")
    eq(
        cache[1:5],
        np.broadcast_to(cache[1, :, 0, None], (4, 64, 4)),
        err_msg="cacheBytes",
    )
    tokens = raw["tokens"].astype(np.int64)
    prefix = tokens[5] - tokens[1]
    if (prefix <= 0).any():
        raise ValueError("Fused must repeat the prefix for the second digit mapping")
    eq(prefix, np.broadcast_to(prefix[:, :1], prefix.shape), err_msg="prefix length")
    reuse = tokens[1].copy()
    reuse[:, 1:] -= prefix[:, 1:]
    eq(tokens[2:5], np.broadcast_to(reuse, (3, 64, 4)), err_msg="reuse tokens")


def _interval(wall):
    # Sample adjacent English/Korean pairs with all four requests intact.
    totals = np.asarray(
        [[fsum(row.ravel()) for row in arm.reshape(32, 8)] for arm in wall[1:3]]
    )
    ids = np.random.default_rng(886003).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(row, minlength=32) for row in ids])
    each, reuse = totals @ counts.T
    sampled = np.sort((each - reuse) / each)
    return np.array([_percentile(sampled, p) for p in (0.025, 0.975)])


def _energy(counters, hits):
    """Keep exact rational millijoules per hit for both energy gates."""
    eq(counters.shape, (6, 8, 2))
    if counters.dtype.kind not in "iu":
        raise ValueError("Expected integer energy readings")
    energy = np.full(6, -1.0)
    per_hit = np.full(6, -1.0)
    exact = [None] * 6
    for i, groups in enumerate(counters.tolist()):
        if all(0 <= before < after for before, after in groups):
            mj = sum(after - before for before, after in groups)
            energy[i] = mj / 1000
            if hits[i]:
                exact[i] = Fraction(mj, int(hits[i]))
                per_hit[i] = float(exact[i] / 1000)
    return energy, per_hit, exact


def audit(raw, ep, lock, truth):
    for k in ("sequence", "order"):
        eq(raw[k], ep[k], err_msg=k)
    check_work(raw)
    _check(raw["scores"], SHAPE + (2, 2), "scores")
    _check(raw["pred"], SHAPE, "pred", codes=2)
    first, second = np.moveaxis(raw["scores"].astype(np.float64), -1, 0)
    difference = first - second
    margin = difference[..., 0] - difference[..., 1]
    _check(margin, SHAPE, "margin")
    decision = (margin > 0).astype(np.int64)
    eq(lock["margins"], margin, strict=True, err_msg="margins")
    eq(lock["pred"], decision, strict=True, err_msg="pred")
    eq(raw["pred"], decision, err_msg="raw pred")

    # Undo the execution shuffle before comparing against the original report key.
    canonical = np.empty_like(decision)
    for i, slots in enumerate(ep["sequence"]):
        canonical[:, i, slots] = decision[:, i]
    chosen = truth["truth"][np.arange(64), :, ep["choice"]]
    hits = (canonical == truth["target"]).sum((1, 2))
    follows = (canonical == chosen).sum((1, 2))
    drift = (decision != decision[1]).sum((1, 2))
    energy, per_hit, exact = _energy(raw["mJ"], hits)
    wall = raw["wallMs"]
    cumulative = np.array(
        [[fsum(arm[:, :k].ravel()) for k in range(1, 5)] for arm in wall]
    )
    total = cumulative[:, -1]
    quantiles = np.array(
        [
            [_latency(panel.ravel()) for panel in (arm[:, :1], arm[:, 1:], arm)]
            for arm in wall
        ]
    )
    peak = raw["peakExtra"].max((1, 2))
    p95 = quantiles[:, 2, 1]
    ci = _interval(wall)
    passed = (
        drift[2] == 0
        and 5 * total[2] <= 4 * total[1]
        and ci[0] > 0
        and exact[2] is not None
        and exact[1] is not None
        and 20 * exact[2] <= 17 * exact[1]
        and 20 * p95[2] <= 21 * p95[1]
        and 20 * int(peak[2]) <= 21 * int(peak[1])
    )
    direct_win = (
        hits[2] > hits[0]
        and hits[2] * total[0] > hits[0] * total[2]
        and p95[2] <= p95[0]
        and peak[2] <= peak[0]
        and exact[2] is not None
        and exact[0] is not None
        and exact[2] <= exact[0]
    )
    return {
        "hits": hits,
        "fidelity": follows,
        "drift": drift,
        "rawDrift": (decision != raw["pred"]).sum((1, 2)),
        "wallMs": total,
        "cpuMs": np.array([fsum(row.ravel()) for row in raw["cpuMs"]]),
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max((1, 2)),
        "storagePeak": raw["storageBytes"].max((1, 2)),
        "basePeak": raw["baseBytes"].max((1, 2)),
        "reservedPeak": raw["reserved"].max((1, 2)),
        "tokens": raw["tokens"].sum((1, 2)),
        "forwards": raw["forwards"].sum((1, 2)),
        "energyJ": energy,
        "joulesPerCorrect": per_hit,
        "goodput": hits * 1000 / total,
        "throughput": 256000 / total,
        "savings": (total[1] - total) / total[1],
        "cumulativeMs": cumulative,
        "wallQuantile": quantiles,
        "ci": ci,
        "passed": passed,
        "fusedPass": drift[5] <= 2 and 5 * total[5] <= 4 * total[1],
        "directWin": direct_win,
    }


def report():
    obs, ep, lock, score = map(data.read, (8860, 8861, 8864, 8865))
    truth = data.labels()
    check_inputs(obs, ep, truth)
    eq(score["target"], truth["target"])
    eq(score["correctSources"], (truth["source"] == ep["choice"]).sum())
    rows = []
    for i in range(2):
        frozen = {k: lock[k][i] for k in ("pred", "margins")}
        rows.append(audit(data.read(8862 + i), ep, frozen, truth))
    checks = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for k, value in checks.items():
        eq(score[k].shape, value.shape, err_msg=k)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[k], value, atol=1e-12, rtol=1e-12, err_msg=k
            )
        else:
            eq(score[k], value, err_msg=k)
    return {
        "run": 8866,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8853, 8854, *range(8860, 8866))],
        "layout": "Chronological and canonical replay with independent paired lifetime resampling and resource gates.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checks[k] for k in ("passed", "fusedPass", "directWin")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8866, "verify"), *report())
