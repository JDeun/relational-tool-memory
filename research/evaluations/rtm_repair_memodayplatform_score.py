"""R8831. Counterfactual allocation gains and measured platform service costs."""

import numpy as np
import rtm_repair_memodayplatform_data as data
from rtm_repair_memodayonestate_score import _codes
from rtm_repair_memodayplatform_policy import METHODS


def _cost(raw, target, future, reference):
    """Charge the timed decisions only. No timing extrapolation to other regimes."""
    timed = _codes(raw["timedPred"], (8, 64, 4))
    if not (timed[..., None] == future).any(-1).all():
        raise ValueError("Timed answer outside offered pair")
    for key in ("wallMs", "cpuMs", "peakExtra", "cacheBytes", "tokens", "forwards"):
        x = raw[key]
        if x.shape != (8, 64) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Invalid measurement {key}")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Nonpositive completion time")
    for key in ("peakExtra", "cacheBytes", "tokens", "forwards"):
        if raw[key][0].any():
            raise ValueError(f"Unexpected direct GPU use in {key}")
    counters = raw["mJ"]
    if counters.shape != (8, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight pairs of energy readings per method")
    before, after = np.moveaxis(counters, -1, 0)
    valid = (
        np.isfinite(before) & np.isfinite(after) & (before >= 0) & (after > before)
    ).all(-1)
    valid[0] = False
    mj = np.full(8, -1, dtype=np.int64)
    mj[valid] = (after[valid] - before[valid]).sum(-1)
    joules = np.where(valid, mj / 1000, -1.0)
    hits = np.count_nonzero(timed == target, axis=(1, 2))
    wall = raw["wallMs"].sum(1, dtype=np.float64)
    latency = np.quantile(raw["wallMs"], [0.5, 0.95], axis=1, method="linear").T
    goodput = 1000 * hits / wall
    peak = raw["peakExtra"].max(1)
    # Compare energy per correct answer in integer millijoules. Missing
    # readings or a zero denominator cannot establish the energy condition.
    baseline = np.array([1, 2])
    passed = (
        (hits[3] >= hits[baseline] + 6)
        & (wall[3] <= 1.02 * wall[baseline])
        & (goodput[3] > goodput[baseline])
        & valid[3]
        & valid[baseline]
        & (hits[baseline] > 0)
        & (100 * mj[3] * hits[baseline] <= 105 * mj[baseline] * hits[3])
    ).all()
    direct_win = (
        (hits[3] > hits[0]) & (latency[3] <= latency[0]).all() & (peak[3] <= peak[0])
    )
    return {
        "timedHits": hits,
        "drift": np.count_nonzero(timed != reference, axis=(1, 2)),
        "wallMs": wall,
        "cpuMs": raw["cpuMs"].sum(1, dtype=np.float64),
        "wallQuantile": latency,
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max(1),
        "tokens": raw["tokens"].sum(1),
        "forwards": raw["forwards"].sum(1),
        "energyJ": joules,
        "joulesPerCorrect": np.divide(
            joules, hits, out=np.full(8, -1.0), where=valid & (hits > 0)
        ),
        "goodput": goodput,
        "passed": passed,
        "directWin": direct_win,
    }


def summarize(future, raw, ep, lock, truth):
    """Score the same 64 policies under three nested recheck interventions."""
    _codes(future, (64, 4, 2))
    source = _codes(truth["source"], (64,), 2)
    target = _codes(truth["target"], (64, 4))
    choice = _codes(ep["choice"], (3, 64), 2)
    paired = ep["paired"]
    if (
        paired.shape != (3, 3, 64)
        or not np.isin(paired, [0, 1]).all()
        or not (paired.reshape(3, 3, 8, 8).sum(-1) == 3).all()
    ):
        raise ValueError("Expected three paired readers per eight policies")
    p = np.arange(64)
    if len(raw) != 2 or (future[..., 0] == future[..., 1]).any():
        raise ValueError("Expected two backbones and distinct platform offers")
    np.testing.assert_array_equal(future[p, :, source], target)
    pred = _codes(lock["pred"], (2, 3, 8, 64, 4))
    native = _codes(lock["native"], (2, 64, 9, 4))
    contrast = _codes(lock["contrast"], (2, 64, 2, 4))
    rebuild = _codes(lock["rebuild"], (2, 64, 2, 4))
    math = _codes(lock["arithmetic"], (2, 64, 9))
    if not (pred[..., None] == future).any(-1).all():
        raise ValueError("Policy prediction outside offered pair")
    for values in (native, contrast, rebuild):
        if not (values[..., None] == future[None, :, None]).any(-1).all():
            raise ValueError("Source prediction outside offered pair")
    for regime, bits in enumerate(choice):
        np.testing.assert_array_equal(
            pred[:, regime, 0], np.stack([future[p, :, bits]] * 2)
        )
    hits = np.count_nonzero(pred == target, axis=(-2, -1))
    # Every policy is included with probability 3/8, even though selections
    # within a template are dependent. The realized uniform arm is separate.
    expected = (5 * hits[:, :, 6] + 3 * hits[:, :, 7]) / 8
    gain = hits[:, :, 1] - expected
    decline = 100 * (gain[:, 0] - gain[:, 2]) >= 5 * 256
    readers = np.stack((native[:, :, 1:3], native[:, :, 3:5], contrast), axis=2)
    adheres = readers == future.transpose(0, 2, 1)[None, :, None]
    selected = choice[1]
    damaged = np.count_nonzero(
        rebuild[:, :, 0] == contrast[:, p, 1 - selected], axis=(1, 2)
    )
    restored = np.count_nonzero(
        rebuild[:, :, 1] == contrast[:, p, selected], axis=(1, 2)
    )
    labels = np.stack([_codes(r["arithmetic"], (64,)) for r in raw])
    np.testing.assert_array_equal(labels[0], labels[1])
    math_hits = np.stack(
        [
            np.count_nonzero(math[:, p, arm] == labels, axis=1)
            for arm in (0, 1 + selected)
        ],
        axis=1,
    )
    costs = [_cost(r, target, future, pred[i, 1]) for i, r in enumerate(raw)]
    timed = {k: np.stack([c[k] for c in costs]) for k in costs[0]}
    real = timed["timedHits"]
    unique = (
        timed["passed"]
        & (real[:, 3, None] >= real[:, 4:6] + 6).all(1)
        & (damaged == 256)
        & (restored == 256)
        & (math_hits[:, 1] + 1 >= math_hits[:, 0])
        & (timed["drift"] == 0).all(1)
    )
    return {
        "target": target,
        "correctSources": np.count_nonzero(choice == source, axis=1),
        "hits": hits,
        "offHits": np.count_nonzero(native[:, :, 0] == target, axis=(1, 2)),
        "instructed": adheres.sum((1, 4)),
        "joint": adheres.all(3).sum((1, 3)),
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "uniformExpected": expected,
        "checkedGain": gain,
        "decline": decline,
        "unique": unique,
        **timed,
    }


def report():
    public, ep, qwen, gemma, lock = map(data.read, range(8826, 8831))
    result = summarize(public["future"], (qwen, gemma), ep, lock, data.labels())
    return {
        "run": 8831,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8826, 8831)],
        "methods": METHODS,
        "layout": (
            "Hits by model, recheck error (0/25/75 percent) and allocation. "
            "Uniform expectation uses exact 3/8 inclusion. Fidelity uses copy, explicit and pair. "
            "Only 25 percent timed. Drift counts changed answers for all eight methods. "
            "Arithmetic uses off and selected copy. Wall and CPU totals and policy p50/p95 in ms, "
            "memory maxima in bytes. Goodput uses timed correct answers/s. Missing energy is -1."
        ),
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8831, "score"), *report())
