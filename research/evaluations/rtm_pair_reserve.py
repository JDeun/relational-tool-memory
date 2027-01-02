"""R838. Reserve two verification slots for later evidence without future leakage."""

import json
from itertools import combinations

import numpy as np
import rtm_pair_delay as delay

second, ROOT, b = delay.second, delay.ROOT, delay.b
SLOT = second.SLOT
CANDIDATES = np.asarray(list(combinations(range(8), 2)))


def reserve(now, late):
    # Select uniformly among the possible top pairs before seeing late scores.
    boundary = np.sort(now)[-2]
    tied = np.isclose(now, boundary, rtol=0, atol=1e-12)
    mandatory = (now > boundary) & ~tied
    valid = (tied | mandatory)[CANDIDATES].all(-1) & (mandatory[CANDIDATES].sum(-1) == mandatory.sum())
    subset = CANDIDATES[valid]
    early = np.zeros((len(subset), 8))
    early[np.arange(len(subset))[:, None], subset] = 1
    later = np.where(early > 0, -np.inf, late)
    cut = np.sort(later, axis=-1)[:, -2, None]
    tie = np.isclose(later, cut, rtol=0, atol=1e-12)
    above = (later > cut) & ~tie
    extra = above + tie * ((2 - above.sum(-1, keepdims=True)) / tie.sum(-1, keepdims=True))
    assert not np.any(early * extra)
    np.testing.assert_allclose(extra.sum(1), 2)
    return early.mean(0), (early + extra).mean(0)


def paths(first, a, c, loss, full):
    mass = first[SLOT, second.CHOICES].prod(-1)
    result = {k: np.zeros_like(full) for k in ("fixed", "reserve", "immediate", "delayed")}
    for choice, weight in zip(second.CHOICES, mass, strict=True):
        if weight == 0:
            continue
        ix = SLOT, choice
        prev = loss[ix]
        early, final = reserve(a[ix], c[ix])
        early2, fixed = reserve(a[ix], a[ix])
        np.testing.assert_allclose(early, early2)
        np.testing.assert_allclose(fixed, second.top_four(a[ix]))
        for k, w in (("fixed", fixed), ("reserve", final), ("immediate", fixed), ("delayed", second.top_four(c[ix]))):
            start = w if k == "immediate" else np.zeros(8) if k == "delayed" else early
            times = np.where(np.arange(8) < 2, start[:, None], w[:, None])
            result[k] += weight * (prev + times * (full - prev))
    return result


def evaluate(v, d):
    flags = np.asarray(d["flags"], bool)
    a, c = [second.conditional(np.asarray(d["x"])[:, :, i], flags)[1]["uncertainty"] for i in (0, 2)]
    first = np.asarray(d["first"])
    y = np.asarray(d["y"])[:, None, :8, None]
    loss = ((np.asarray(d["p"]["checked"]) - y) ** 2).transpose(0, 1, 3, 2)
    full = (np.asarray(d["p"]["both"]) - y[..., 0]) ** 2
    result = {}
    for g, schedule in enumerate(second.half.schedules()[v]):
        for cfg in schedule:
            ix = 8 * g + SLOT, cfg
            for k, r in paths(first[ix], a[ix], c[ix], loss[ix], full[ix]).items():
                result.setdefault(k, np.full_like(full, np.nan))[ix] = r
    ref, novel = delay.evaluate(v, d)
    np.testing.assert_allclose(result["immediate"], ref["immediate"])
    np.testing.assert_allclose(result["delayed"], ref["late"])
    np.testing.assert_allclose(result["fixed"][:, :, :2], result["reserve"][:, :, :2])
    return result, novel


if __name__ == "__main__":
    path = ROOT / "rtm-autoresearch-837-streams.json.gz"
    assert b.decoder.sha256_file(path) == json.loads((ROOT / "rtm-autoresearch-837-delay.json").read_bytes())["sha256"]
    archive = b.fresh.read(path)
    rows = [evaluate(v, archive[str(v)]) for v in delay.update.TEST]
    stats = {}
    for k in rows[0][0]:
        blocks = np.stack([r[k] - r["reserve"] for r, n in rows]).reshape(4, 4, 8, -1).mean((2, 3))
        stats[k] = {
            "brier": float(np.mean([r[k].mean() for r, n in rows])),
            "novel": float(np.mean([r[k][n].mean() for r, n in rows])),
            "gain": float(blocks.mean()),
            "bounds": second.audit.bootstrap(blocks),
        }
    passed = (
        min(stats[k]["gain"] for k in ("immediate", "delayed", "fixed")) >= 0.0005
        and stats["immediate"]["bounds"][0] > 0
        and stats["reserve"]["novel"] <= stats["immediate"]["novel"]
    )
    b.decoder.print_report({"run": 838, "newTargets": 0, "scores": stats, "advance": passed})
