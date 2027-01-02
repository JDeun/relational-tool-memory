"""R9041. Independent twin replay, paired intervals and observational bound."""

import numpy as np
from rtm_repair_memodaytwincause_sql import Service, generate


def _binary(a, shape):
    if a.shape != shape or a.dtype.kind not in "biu" or not np.isin(a, (0, 1)).all():
        raise ValueError(f"Expected a binary array of shape {shape}")


def _replay(lock, worlds):
    _binary(lock["old"], (4, 512, 8, 8))
    _binary(lock["report"], (4, 512, 8, 8))
    if len(worlds) != 4:
        raise ValueError("Expected four conditions")
    targets = []
    for r, hidden in enumerate(worlds):
        with Service(hidden) as db:
            old, report = db.observe()
            truth = db.truth()
        eq = np.testing.assert_array_equal
        eq(old, hidden["old"])
        eq(old, lock["old"][r])
        eq(report, lock["report"][r])
        for s, b, actual in zip(hidden["s"], hidden["b"], truth, strict=True):
            eq(actual, old ^ s[..., None])
            # Both hidden assignments must generate the exact same report.
            eq(report, actual ^ b[..., None])
        targets.append(hidden["b"])
    return np.stack(targets)


def _intervals(per_pair):
    # Average of the two arms' differences within each twin pair. Bincount
    # weights give paired bootstrap means without expanding all the raw votes.
    gain = per_pair[:, :1] - per_pair
    draws = np.random.default_rng(903740).integers(512, size=(4096, 512))
    weights = np.stack([np.bincount(row, minlength=512) for row in draws])
    ordered = np.sort(gain @ weights.T, axis=-1)
    out = np.empty((4, 7, 2))
    for j, numerator in enumerate((1, 39)):
        i, rem = divmod((4096 - 1) * numerator, 40)
        out[..., j] = ((40 - rem) * ordered[..., i] + rem * ordered[..., i + 1]) / (
            40 * 512
        )
    return out


def check(lock, worlds, expected):
    pred = lock["pred"]
    _binary(pred, (4, 7, 2, 512, 8))
    if pred.dtype != np.int64:
        raise ValueError("Expected int64 monitor predictions")
    if not np.array_equal(pred[:, 6, 0], pred[:, 6, 1]):
        raise ValueError(
            "Observation-only choices differed across indistinguishable twins"
        )
    target = _replay(lock, worlds)
    # Each group corresponds to eight answers. Each twin contributes half.
    per_pair = 4 * np.count_nonzero(pred == target[:, None], axis=(2, 4))
    hits = per_pair.mean(-1)
    delta = hits[:, :1] - hits
    ci = _intervals(per_pair)
    # For each conflicting group the common decision must lose in one twin.
    losses = np.count_nonzero(target[:, 0] != target[:, 1], axis=-1)
    ceiling = 64 - 4 * losses.mean(-1)
    if np.any(per_pair[:, 6] > 64 - 4 * losses) or np.any(hits[:, 6] > ceiling):
        raise ValueError("Observation-only arm exceeds its paired ceiling")
    wins = (delta >= 1) & (ci[..., 0] > 0)
    checked = {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        "passed": wins[:, 1:3].all(-1),
        "strong": wins[:, 1:6].all(-1),
        "ceiling": ceiling,
    }
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unexpected R9040 field")
    for key, value in checked.items():
        np.testing.assert_array_equal(expected[key], value, strict=True, err_msg=key)
    return checked


def report():
    import rtm_repair_memodaytwincause_data as data

    worlds = [generate(512, 903711 + r, *rates) for r, rates in enumerate(data.RATES)]
    checked = check(data.read(9039), worlds, data.read(9040))
    return {
        "run": 9041,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9037, 9039, 9040)],
        "layout": "Rebuilt both hidden SQL assignments and observed reports, verified paired bootstrap limits, observation-only ceiling and superiority gates.",
    }, {
        "reproduced": np.ones(4, dtype=bool),
        "passed": checked["passed"],
        "strong": checked["strong"],
        "ceiling": checked["ceiling"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaytwincause_data as data

    data.io.save(data.file(9041, "verify"), *report())
