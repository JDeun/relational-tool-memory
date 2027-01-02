"""R2765–2769. Reanalyse one common verification decision across five signed trials."""

import json
import sys

import numpy as np
import rtm_carry_online_current_boundary_trial as boundary
import rtm_carry_online_current_pool_trial as pool
import rtm_carry_online_current_recall_trial as recall
import rtm_carry_online_current_spread_trial as spread
import rtm_carry_online_current_trust_trial as trust
import torch

TRIALS = {2397: recall, 2465: trust, 2550: pool, 2654: spread, 2739: boundary}
SCHEDULES = ("alarm", "fourth")
SEEDS = (276801, 276802)
DRAWS = 20000
ROOT = boundary.seal.SEAL.parent


def checked(m, data, doc, alarm):
    name = "updated" if m is recall else "full"
    names = list(doc["names"])
    assert tuple(doc["schedules"]) == SCHEDULES
    base = data["base"]
    forecasts = doc["forecast"]
    stops = trust.frozen.schedule(data["x"], alarm)
    np.testing.assert_array_equal(stops, doc["stop"])
    h, p = np.indices((256, 9))
    grid, steps, branches = data["grid"], data["steps"], data["verified"]
    full = []
    for t, stop in enumerate(stops):
        assert ((stop >= 0) & (stop < 4)).all()
        available = grid[h, p, stop, :, 0]
        best = np.where(np.arange(4) <= stop[..., None], available, -np.inf)
        j = 3 - best[..., ::-1].argmax(-1)
        saved = doc["choices"][t]
        if m is recall:
            saved = saved[names.index(name)]
            np.testing.assert_array_equal(base, doc["base"])
        else:
            np.testing.assert_array_equal(base, forecasts[t, names.index("none")])
        np.testing.assert_array_equal(j, saved)
        after = np.arange(64) >= steps[h, stop][..., None] + 2
        pred = np.where(after, branches[h, p, j], base)
        np.testing.assert_allclose(
            pred, forecasts[t, names.index(name)], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(pred[~after], base[~after])
        full.append(pred)
    return np.stack([base, *full])


def read(run, m, all_ids):
    panel, seal = m.panel, m.seal
    kind = m.__name__.split("_")[-2]
    path = ROOT / f"rtm-autoresearch-{run}-{kind}.json"
    result = json.loads(path.read_text())
    meta = json.loads(seal.SEAL.read_text())
    key = panel.digest(meta)
    assert result["seal"] == key and result["run"] == run
    source = seal.read.data if m in (recall, trust) else m.frozen.data
    for p in (source.PATH, m.frozen.PATH, panel.PATH, seal.read.PATH):
        assert meta["files"][str(p.resolve().relative_to(seal.REPO))] == seal.sha(p)
    with (
        np.load(source.PATH) as data,
        np.load(m.frozen.PATH) as doc,
        np.load(seal.read.PATH) as r,
    ):
        alarm = r["scores"][0] if m is recall else r["alarm"]
        pred = checked(m, data, doc, alarm)
    raw = panel.b.fresh.read(panel.PATH)
    entries = raw["entries"]
    ids = [x for item in entries for x in panel.prior.panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and all_ids.isdisjoint(ids)
    assert panel.digest(sorted(ids)) == raw["ids"]
    all_ids.update(ids)
    decoded = []
    for item in entries:
        v = item["version"]
        target = seal.target(v)
        arc = panel.b.fresh.read(target)
        info = result["sources"][str(v)]
        assert (
            info["sha256"] == seal.sha(target)
            and info["publication"] == arc["publication"]
        )
        decoded.append(m.decode(item, arc, key))
    y, phase = [np.concatenate(x) for x in zip(*decoded, strict=True)]
    matched = np.array([e["matched"] for e in entries], bool).reshape(256)
    np.testing.assert_array_equal(m.W, boundary.W)
    risk = np.average((pred - y[None, :, None, :]) ** 2, axis=2, weights=m.W)
    for i, env in enumerate(("usual", "shifted")):
        idx = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(SCHEDULES):
            b = result["rows"][env][schedule]["brier"]
            assert abs(b["none"] - risk[0, idx].mean()) < 1e-13
            assert (
                abs(b["updated" if m is recall else "full"] - risk[1 + t, idx].mean())
                < 1e-13
            )
    mask = np.stack([np.ones_like(y, bool), matched[:, None] & (phase == 3)])
    delta = risk[0] - risk[1:]
    # Each request has a single outcome shared by all paths.
    check = np.einsum(
        "shpt,p->sht",
        (pred[0] - pred[1:]) * (pred[0] + pred[1:] - 2 * y[:, None, :]),
        m.W,
    )
    np.testing.assert_allclose(check, delta, rtol=0, atol=1e-14)
    print(run, len(all_ids), file=sys.stderr, flush=True)
    return (delta[:, None] * mask).sum(-1), mask.sum(-1), seal.sha(path)


def aggregate(num, den, seed):
    # Keep the same resampled histories across both schedules and both outcomes.
    count = num.shape[0]
    assert num.shape == (count, 2, 2, 128) and den.shape == (count, 2, 128)
    rng = np.random.default_rng(seed)
    a = np.zeros((DRAWS, 2, 2))
    b = np.zeros((DRAWS, 2))
    for x, y in zip(num, den, strict=True):
        sample = rng.multinomial(32, np.full(32, 1 / 32), size=(DRAWS, 4)).reshape(
            DRAWS, 128
        )
        a += (sample @ x.reshape(4, 128).T).reshape(-1, 2, 2)
        b += sample @ y.T
    x, y = num.sum(-1), den.sum(-1)
    assert b.min() > 0 and y.min() > 0
    mean = x.sum(0) / y.sum(0)
    one = x / y[:, None, :]
    omit = (x.sum(0) - x) / (y.sum(0) - y)[:, None, :]
    return mean, a / b[:, None, :], one, omit, y


def combine(groups):
    contrasts = {}
    totals = {}
    for i, env in enumerate(("usual", "shifted")):
        mean, boot, one, omit, counts = groups[i]
        totals[env] = counts.tolist()
        for t, s in enumerate(SCHEDULES):
            for j, k in enumerate(("all", "matchedReturn")):
                contrasts[f"{s}/{k}/{env}"] = (
                    mean[t, j],
                    boot[:, t, j],
                    one[:, t, j],
                    omit[:, t, j],
                )
    for s in SCHEDULES:
        for k in ("all", "matchedReturn"):
            a, b = (contrasts[f"{s}/{k}/{e}"] for e in ("usual", "shifted"))
            contrasts[f"{s}/{k}/difference"] = tuple(
                x - y for x, y in zip(a, b, strict=True)
            )
    assert len(contrasts) == 12
    scale = {key: v[1].std(ddof=1) for key, v in contrasts.items()}
    assert min(scale.values()) > 0
    maximum = np.maximum.reduce(
        [abs(v[1] - v[0]) / scale[k] for k, v in contrasts.items()]
    )
    critical = float(np.quantile(maximum, 0.95))
    rows = {}
    for k, (m, _, one, omit) in contrasts.items():
        half = critical * scale[k]
        rows[k] = {
            "mean": float(m),
            "interval": [float(m - half), float(m + half)],
            "byTrial": one.tolist(),
            "omit": omit.tolist(),
        }
    reverse = np.ones(len(groups[0][2]), bool)
    decisions = {}
    for s in SCHEDULES:
        a, b, d = (rows[f"{s}/all/{k}"] for k in ("usual", "shifted", "difference"))
        reverse &= (np.array(a["byTrial"]) > 0) & (np.array(b["byTrial"]) < 0)
        decisions[s] = (
            a["interval"][0] > 0 and b["interval"][1] < 0 and d["interval"][0] > 0
        )
    return {
        "rows": rows,
        "counts": totals,
        "critical": critical,
        "bothReversed": reverse.tolist(),
        "decision": decisions,
    }


def report():
    ids = set()
    x, y, hashes = zip(*(read(n, m, ids) for n, m in TRIALS.items()), strict=True)
    assert len(ids) == 81920
    groups = [
        aggregate(np.stack(x)[..., i : i + 128], np.stack(y)[..., i : i + 128], seed)
        for i, seed in zip((0, 128), SEEDS, strict=True)
    ]
    return {
        "run": 2769,
        "order": list(TRIALS),
        "hashes": hashes,
        "requests": len(ids),
        "draws": DRAWS,
        "seeds": SEEDS,
        **combine(groups),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
