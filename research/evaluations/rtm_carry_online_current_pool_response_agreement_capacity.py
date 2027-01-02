"""R2939–2944. Audit usable headroom of the bounded agreement update."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_agreement_fit as prior
import torch

bounds, prev, read, old = prior.bounds, prior.prev, prior.read, prior.old
COLUMNS = (
    "baseline",
    "actual",
    "upper",
    "signalUpper",
    "capacity",
    "signalCapacity",
    "movement",
    "eligible",
    "saturated",
    "sameBase",
    "zeroSignal",
)


def endpoint(p, d, y):
    assert (d >= 0).all() and (p - d).min() >= -1e-11 and (p + d).max() <= 1 + 1e-11
    best = p + (2 * y - 1) * d
    loss = (best - y) ** 2
    np.testing.assert_allclose(
        loss, np.minimum((p + d - y) ** 2, (p - d - y) ** 2), atol=1e-13, rtol=0
    )
    return loss


def inspect(n, data, w):
    (x, z, change, _), (original, b, y, masks, steps, flips) = data
    d, stops, pair, live, _, _ = read.load(n)
    np.testing.assert_array_equal(steps, d["steps"])
    np.testing.assert_array_equal(flips, d["flips"])
    np.testing.assert_array_equal(b, d["base"])
    j = read.panels.archive.inputs(n)[3]
    h, p = np.indices((256, 9))
    common = prior.fit.fixed()
    out = []
    for t, stop in enumerate(stops):
        pos = h, p, stop
        wrong = pair[pos][..., 0, 1, 3].astype(bool)
        use = (~wrong[..., None]) & live[pos]
        selected = j[pos]
        f = d["verified"][h, p, selected]
        design = torch.from_numpy(x[:, t])
        a = prior.fit.base.withhold(design[..., 15], design @ common).numpy()
        sat = (a == 0) | (a == 1)
        same = b == f
        D = np.abs(change[:, t])
        np.testing.assert_allclose(
            D, use * a * (1 - a) * abs(b - f), atol=1e-14, rtol=0
        )
        assert not D[sat | same | ~use].any()
        signals = z[:, t, :, :3]
        offsets = prior.adjust(
            design, torch.from_numpy(signals), torch.from_numpy(w[:3])
        ).numpy()
        rows = []
        for i in range(3):
            zero = ~signals[:, :, i].any(-1)[..., None]
            radius = np.where(zero, 0, D)
            start = original[:, t, :, i]
            shift = offsets[:, :, i] * change[:, t]
            assert (abs(shift) <= radius + 1e-14).all()
            y0 = y[:, None, :]
            base = (b - y0) ** 2
            actual = base - (start + shift - y0) ** 2
            upper = base - endpoint(start, D, y0)
            tight = base - endpoint(start, radius, y0)
            assert (upper >= tight - 1e-13).all() and (tight >= actual - 1e-13).all()
            vals = np.stack(
                [
                    base - (start - y0) ** 2,
                    actual,
                    upper,
                    tight,
                    D,
                    radius,
                    abs(shift),
                    use,
                    use & sat,
                    use & same,
                    use & zero,
                ]
            )
            rows.append(np.einsum("khpt,p->kht", vals, old.W))
        out.append(rows)
    return np.einsum("smkht,lht->smklh", np.array(out), masks), masks.sum(-1)


def report(lock):
    path = bounds.ROOT / "rtm-autoresearch-2938-agreement-fit.json"
    assert prior.fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    baseline = bounds.ROOT / "rtm-autoresearch-2769-verification.json"
    assert prior.fit.model.sha(baseline) == old.BASELINE
    hashes = json.loads(baseline.read_text())["hashes"]
    methods, scalar, idx, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    stats = []
    for i, n in enumerate(prior.TRIALS):
        data = prior.prepare(n, hashes[i], ids, methods, scalar, idx[i])
        fit = source["folds"][str(n)]
        assert n not in fit["trained"]
        w = np.array(fit["theta"])
        raw, counts, _ = prior.evaluate(data, w)
        num, den = inspect(n, data, w)
        np.testing.assert_array_equal(counts, den)
        np.testing.assert_allclose(raw[:, :3], num[:, :, :2], atol=1e-12, rtol=0)
        stats.append((num, den))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    num, den = [np.stack(v) for v in zip(*stats, strict=True)]
    rows = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(old.cohorts.SCHEDULES):
            for r, phase in enumerate(bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                mean = num[:, t, :, :, r, sl].sum((0, -1)) / den[:, r, sl].sum()
                row = {}
                for k, v in zip(prior.MODELS[:3], mean, strict=True):
                    ref = source["rows"][key]["means"]
                    assert abs(v[0] - ref[k + "/original"]) < 1e-13
                    assert abs(v[1] - ref[k + "/learned"]) < 1e-13
                    values = dict(zip(COLUMNS, v.tolist(), strict=True))
                    values["ratio"] = float(v[6] / v[5]) if v[5] > 0 else None
                    row[k] = values
                rows[key] = row
    return {"run": 2944, "source": lock, "ids": len(ids), "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
