"""R7839. Check selective evidence integration via exact fractions and error masses."""

from fractions import Fraction

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memowhichside_verify import _votes


def _clarity(pair):
    a, b = map(int, pair)
    return Fraction(abs(a - b), a + b) if a + b else Fraction(0)


def _route(support):
    s = np.asarray(support)
    if s.shape != (64, 2, 4, 2, 3, 2) or s.dtype.kind not in "iu" or (s < 0).any():
        raise ValueError("Malformed support")
    np.testing.assert_array_equal(s[:, :, :, 0], s[:, :, :, 1, :, ::-1])
    # Sum over all three expression groups for one canonical display.
    counts = s[:, :, :, 0].sum(3)
    out = np.empty((64, 2, 2, 2, 8), dtype=np.int8)
    for i, h, p in np.ndindex(64, 2, 2):
        both = s[i, p, 2 + (h != p), 0]
        if (both > np.minimum(s[i, h, 0, 0], s[i, p, 1, 0])).any():
            raise ValueError("Joint evidence cannot create additional hypotheses")
        joint = counts[i, p, 2 + (h != p)]
        total = sum(map(int, joint))
        value = _clarity(joint)
        for anchor, single in enumerate((counts[i, h, 0], counts[i, p, 1])):
            reference = _clarity(single)
            out[i, h, p, anchor] = (
                2 if value > reference else anchor,
                anchor,
                2 if total else anchor,
                2,
                1,
                0,
                2 if 0 < total < sum(map(int, single)) else anchor,
                2 if total and value >= reference else anchor,
            )
    np.testing.assert_array_equal(out[::4, 0], out[::4, 1])
    return out


def _endpoints(vote, routes, drift, quality):
    # Score each anchor separately at fixed probabilities. Drift is expressed
    # in quarters and probe quality in twentieths, so all counts are integral.
    old = np.stack((4 - drift, drift))
    recent = np.stack((quality, 20 - quality))
    total = np.zeros((2, 16, len(drift), len(quality), 9, 2, 8), dtype=np.int64)
    for h, p in np.ndindex(2, 2):
        outputs = np.stack(
            (vote[:, :, h, 0], vote[:, :, p, 1], vote[:, :, p, 2 + int(h != p)]),
            axis=-1,
        )
        selected = np.take_along_axis(
            outputs[..., None, :], routes[None, :, h, p, None], axis=-1
        )
        grouped = selected.reshape(2, 16, 4, 9, 2, 8).sum(2)
        # Positive votes favor truth zero. Subtract the mass of truth one
        # at this observed pair, leaving ties exactly at the baseline.
        diff = np.outer(old[h], recent[p]) - np.outer(old[1 - h], recent[1 - p])
        total += grouped[:, :, None, None] * diff[..., None, None, None]
    # Four tools, two truths, 80 joint tickets, signed half-points.
    return 0.5 + total / (4 * 2 * 80 * 2)


def reconstruct(d, z, a):
    gate = np.asarray(a["accept"])[..., 0]
    if gate.shape != (2, 2, 5) or not ((gate >= 0) & (gate <= 1)).all():
        raise ValueError("Invalid audit probabilities")
    routes = _route(d["support"])
    vote = _votes(z["vote"], (2, 64, 2, 4, 9))
    np.testing.assert_array_equal(vote[:, ::4, 0, 0], vote[:, ::4, 1, 0])
    drift = np.arange(3)
    quality = np.array([12, 16, 20])
    data = _endpoints(vote, routes, drift, quality)
    choose = quality >= 5 * (4 - drift[:, None])
    known = np.where(choose[..., None, None], data[..., 1, :], data[..., 0, :])
    anchors = _endpoints(vote, routes, drift[:2], np.arange(11, 20, 2))
    early, recent = np.moveaxis(anchors, -2, 0)
    unknown = early + gate[:, None, None, :, :, None, None] * (recent - early)
    groups = known.sum((2, 3)) / 18 + unknown.sum((0, 3, 4)) / 40
    return routes, {
        "known": known,
        "unknown": unknown,
        "groups": groups,
        "overall": groups.mean(1),
    }


def verify(d, z, a, x, y):
    routes, metrics = reconstruct(d, z, a)
    np.testing.assert_array_equal(x["route"], routes)
    _check({key: y[key] for key in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memocalc_data as src
    import rtm_repair_memocalcaudit_policy as audit
    import rtm_repair_memocalcselect_policy as p

    sources = (7822, 7825, 7834, 7837, 7838)
    paths = (
        src.file(7822, "data"),
        src.file(7825, "policy"),
        audit.file(7834, "policy"),
        p.file(7837, "policy"),
        p.file(7838, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7839,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Compare exact ratios of support imbalances. Score each possible trusted record conditional on observed versions, then separately combine known-rate and audit-based choices.",
    }
    if save:
        p.io.save(p.file(7839, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
