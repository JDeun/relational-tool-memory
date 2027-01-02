"""R8818. Score source emphasis separately from isolated four-request costs."""

import numpy as np
import rtm_repair_memodaypush_data as data
from rtm_repair_memodayonestate_score import _codes

READERS = ("off", "copy", "explicit", "push", "contrast")
TIMED = ("direct", "copy", "push", "contrast")


def _cost(raw, reference, target, future):
    """Use isolated answers for throughput and count any change from diagnosis."""
    timed = _codes(raw["timedPred"], (4, 64, 4))
    if not (timed[..., None] == future).any(-1).all():
        raise ValueError("Timed answer outside the two offered rooms")
    np.testing.assert_array_equal(timed[0], reference[0], err_msg="direct")
    for name in ("wallMs", "cpuMs", "peakExtra", "cacheBytes", "tokens", "forwards"):
        value = raw[name]
        if value.shape != (4, 64) or not np.isfinite(value).all() or (value < 0).any():
            raise ValueError(f"Invalid timing panel {name}")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Nonpositive completion time")
    for name in ("tokens", "cacheBytes", "forwards", "peakExtra"):
        if raw[name].dtype.kind not in "iu" or raw[name][0].any():
            raise ValueError(f"Invalid GPU counter {name}")
    if (raw["tokens"][1:] <= 0).any() or (raw["cacheBytes"][1:] <= 0).any():
        raise ValueError("Missing token or cache measurement")
    counters = raw["mJ"]
    if counters.shape != (4, 8, 2):
        raise ValueError("Expected energy readings per group of eight policies")
    start, end = np.moveaxis(counters.astype(np.float64), -1, 0)
    valid = (np.isfinite(start) & np.isfinite(end) & (start >= 0) & (end > start)).all(
        -1
    )
    valid[0] = False
    joules = np.full(4, -1.0)
    joules[valid] = (end[valid] - start[valid]).sum(-1) / 1000

    hits = (timed == target).sum((1, 2))
    wall = raw["wallMs"].sum(1)
    peak = raw["peakExtra"].max(1)
    quantiles = np.quantile(raw["wallMs"], [0.5, 0.95], axis=1, method="linear").T
    half = all(
        np.array_equal(2 * raw[k][2], raw[k][3]) for k in ("tokens", "cacheBytes")
    )
    cost_pass = half and quantiles[2, 0] < quantiles[3, 0] and peak[2] < peak[3]
    direct_win = (
        hits[2] > hits[0]
        and (quantiles[2] <= quantiles[0]).all()
        and peak[2] <= peak[0]
    )
    return {
        "timedHits": hits,
        "drift": np.count_nonzero(timed != reference, axis=(1, 2)),
        "wallMs": wall,
        "cpuMs": raw["cpuMs"].sum(1),
        "wallQuantile": quantiles,
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max(1),
        "tokens": raw["tokens"].sum(1),
        "forwards": raw["forwards"].sum(1),
        "energyJ": joules,
        "joulesPerCorrect": np.divide(
            joules, hits, out=np.full(4, -1.0), where=valid & (hits > 0)
        ),
        "goodput": 1000 * hits / wall,
        "costPass": cost_pass,
        "directWin": direct_win,
    }


def summarize(future, raw, lock, truth):
    """Separate instructed source fidelity from correctness under observed evidence."""
    _codes(future, (64, 4, 2))
    source = _codes(truth["source"], (64,), 2)
    target = _codes(truth["target"], (64, 4))
    choice = _codes(lock["source"], (64,), 2)
    p = np.arange(64)
    if len(raw) != 2 or np.any(future[..., 0] == future[..., 1]):
        raise ValueError("Expected two backbones and distinct room offers")
    np.testing.assert_array_equal(future[p, :, source], target)
    pred = _codes(lock["pred"], (2, 64, 9, 4))
    contrast = _codes(lock["contrast"], (2, 64, 2, 4))
    math = _codes(lock["arithmetic"], (2, 64, 9))
    for rows in (pred, contrast):
        if not (rows[..., None] == future[None, :, None]).any(-1).all():
            raise ValueError("Locked answer outside the two offered rooms")

    # Off has a single prediction shared by both requested sources.
    arms = np.array([[0, 0], [1, 2], [3, 4], [5, 6]])
    readers = np.concatenate((pred[:, :, arms], contrast[:, :, None]), axis=2)
    adheres = readers == future.transpose(0, 2, 1)[None, :, None]
    instructed = adheres.sum((1, 4))
    both = adheres.all(axis=3)
    groups = both.reshape(2, 4, 16, 5, 4).sum((2, 4)).transpose(0, 2, 1)
    joint = groups.sum(-1)

    chosen = np.where(
        choice[None, :, None, None], readers[..., 1, :], readers[..., 0, :]
    )
    direct = np.broadcast_to(future[p, :, choice][None, :, None], (2, 64, 1, 4))
    answers = np.concatenate((chosen, direct), axis=2)
    correct = answers == target[None, :, None]
    hits_by_group = correct.reshape(2, 4, 16, 6, 4).sum((2, 4)).transpose(0, 2, 1)
    hits = hits_by_group.sum(-1)
    opposite = np.where(choice[None, :, None], pred[:, :, 5], pred[:, :, 6])
    damaged = (pred[:, :, 7] == opposite).sum((1, 2))
    restored = (pred[:, :, 8] == chosen[:, :, 3]).sum((1, 2))

    labels = np.stack([_codes(r["arithmetic"], (64,)) for r in raw])
    np.testing.assert_array_equal(labels[0], labels[1])
    math_index = np.stack(
        (np.zeros_like(choice), 1 + choice, 3 + choice, 5 + choice), axis=1
    )
    math_hits = (math[:, p[:, None], math_index] == labels[..., None]).sum(1)
    improved = (
        (100 * (joint[:, 3] - joint[:, 1]) >= 5 * 256)
        & (hits[:, 3] >= hits[:, 1])
        & (damaged == 256)
        & (restored == 256)
    )
    passed = (
        improved
        & (100 * instructed[:, 3] >= 90 * 256).all(1)
        & (100 * joint[:, 3] >= 80 * 256)
        & (100 * (joint[:, 2] - joint[:, 3]) <= 2 * 256)
        & (100 * (math_hits[:, 0] - math_hits[:, 3]) <= 2 * 64)
    )

    reference = answers[:, :, [5, 1, 3, 4]].transpose(0, 2, 1, 3)
    costs = [_cost(r, reference[i], target, future) for i, r in enumerate(raw)]
    return {
        "target": target,
        "correctSources": np.asarray(np.count_nonzero(choice == source)),
        "hits": hits,
        "hitsByGroup": hits_by_group,
        "instructed": instructed,
        "joint": joint,
        "byGroup": groups,
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "improved": improved,
        "passed": passed,
        **{k: np.stack([c[k] for c in costs]) for k in costs[0]},
    }


def report():
    obs, qwen, gemma, lock = map(data.read, (8813, 8815, 8816, 8817))
    result = summarize(obs["future"], (qwen, gemma), lock, data.labels())
    return {
        "run": 8818,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8813, 8818)],
        "readers": READERS,
        "timed": TIMED,
        "layout": (
            "Model by reader. Hits and hitsByGroup append direct. Groups contain 16 policies. "
            "Arithmetic uses off then the chosen copy, explicit and push. "
            "Isolated four-order timing by timed method, drift counts changed answers vs diagnostics. "
            "Wall and CPU totals and policy p50/p95 in ms, peak and cache maxima in bytes. "
            "Goodput is timed correct orders/s. Invalid GPU energy or cost is -1."
        ),
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8818, "score"), *report())
