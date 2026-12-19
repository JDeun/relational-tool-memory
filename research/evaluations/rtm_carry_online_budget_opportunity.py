"""R4053-4064. Where did an extra observation have leverage to change the forecast?"""

import json

import numpy as np
import rtm_carry_online_budget_sign_bound as bound
import torch

score = bound.score
prior = bound.prior
cross = prior.both.prior.cross
dual = prior.both.dual
sha = bound.sha


def panels():
    assert sha(cross.PATH) == prior.both.LOCK and sha(cross.SOURCE) == cross.LOCK
    folds = json.loads(cross.PATH.read_text())["folds"]
    development = json.loads(cross.SOURCE.read_text())
    d, _ = dual.fit.inputs()
    masks = score.prior.cause.fit.prev.load()["masks"]
    phases = score.prior.cause.data.PHASES
    for i, n in enumerate(dual.base.calibration.past.RUNS):
        mask = dict(zip(phases, masks[i], strict=True))
        u = d["arrival"][i]
        with np.load(dual.base.calibration.past.output(i)) as f:
            assert int(f["trial"]) == n
            ab = np.where(np.arange(64) >= u[None, :, None, None], f["cross"][0], 0.0)
        fold = folds[i]
        assert fold["excluded"] == i and i not in fold["training"]
        yield (
            n,
            d["first"][i],
            d["second"][i],
            ab,
            d["weight"][i, :, 0],
            d["targets"][i],
            u,
            d["nextStep"][i],
            np.array(fold["beta"]),
            mask,
            fold,
        )
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, v, *_ = panel
        assert n == meta[0] == score.factor.RUNS[i]
        num, lock = score.factor.alignment.SOURCES[i]
        source = bound.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert sha(source) == lock
        with np.load(source) as f:
            u = f["steps"][:, 5] + 2
        ab = score.study.cross_predictions(i)[0]
        yield (
            n,
            p,
            q,
            ab,
            w,
            y,
            u,
            v,
            np.array(development["development"]["direction"]["beta"]),
            meta[2],
            None,
        )


def summary(p, q, ab, w, y, u, v, beta, mask):
    ids, d, e, m, h, k = cross.prior.observations(p, q, ab, w, y, u, v)
    selected = mask[h, k]
    d, e, m, h, k, idx = [a[selected] for a in (d, e, m, h, k, ids[4])]
    late = (v[h] > u[h]) & (k >= v[h])
    age = k - np.where(late, v[h], u[h])
    np.testing.assert_array_equal(idx, 128 * late + 2 * age + (d > 0))
    assert (age >= 0).all()
    b = beta[idx]
    denom = int(mask.sum())
    diff = ab + 0.8 * (q - ab) - p
    direct = (w[:, :, None] * diff**2).sum(1) * mask
    active = (np.where(w[:, :, None] > 0, abs(diff), 0).max(1) > 0) & mask
    count = np.unique(h * 64 + k).size
    assert count == active.sum()
    exact = m * d * d
    per = np.bincount(h, exact, minlength=256)
    np.testing.assert_allclose(per, direct.sum(1), rtol=0, atol=1e-14)
    fixed = m * (e**2 - (e - d) ** 2)
    table = m * (e**2 - (e - d * b) ** 2)
    free = fixed.clip(min=0)
    np.testing.assert_allclose(
        free, m * np.where(2 * e * d > d * d, 2 * e * d - d * d, 0), rtol=0, atol=1e-15
    )
    assert (free >= table - 1e-15).all()

    def stats(use):
        a = h[use]
        pairs = a * 64 + k[use]
        rows = np.unique(a)
        mass = np.bincount(a, exact[use], minlength=256)
        den = float(mass.sum())
        contributions = np.stack(
            [
                np.bincount(a, val[use], minlength=256)
                for val in (exact, fixed, table, free)
            ]
        )
        return {
            "histories": len(rows),
            "requests": int(np.unique(pairs).size),
            "aboveTolerance": [
                len(np.unique(vv[abs(d[use]) > 1e-12])) for vv in (a, pairs)
            ],
            "topShare": float(mass.max() / den) if den else None,
            "equivalent": float(den**2 / (mass @ mass)) if den else None,
            "mass": den,
            "gain": (contributions[1:].sum(1) / denom).tolist(),
            "contributions": {str(j): contributions[:, j].tolist() for j in rows},
        }

    doc = {
        name: stats(use)
        for name, use in (
            ("initial", ~late),
            ("late", late),
            ("total", np.ones_like(late)),
        )
    }
    assert doc["initial"]["requests"] + doc["late"]["requests"] == count
    np.testing.assert_allclose(
        np.add(doc["initial"]["gain"], doc["late"]["gain"]),
        doc["total"]["gain"],
        rtol=0,
        atol=1e-15,
    )
    doc.update(denominator=denom, historyDenominator=int(mask.any(1).sum()))
    return doc


def report():
    ref = bound.ROOT / "rtm-autoresearch-4004-both-writes.json"
    assert (
        sha(ref) == "a42920c9da9c25537e518cad21ef2b793b1c8da01b9d19a5ae0dc49bba405612"
    )
    saved = json.loads(ref.read_text())
    old = bound.ROOT / "rtm-autoresearch-4032-sign-bound.json"
    assert (
        sha(old) == "7c1e9b18d509c680f7b3ebb89ba5d6a02be372e7f8d916ec458049be0ec091ef"
    )
    limits = json.loads(old.read_text())["families"]["4004"]
    errors = []
    rows = {}
    for n, p, q, ab, w, y, u, v, beta, mask, fold in panels():
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            for name in ("all", "change"):
                subset = mask[name] & (np.arange(256)[:, None] >= 128)
                info = summary(p[t], q[t], ab[t], w[t], y, u, v, beta, subset)
                key = f"shifted/{schedule}/{name}"
                tag = f"{n}/{key}"
                fixed, table, free = info["total"]["gain"]
                if fold is not None:
                    if name == "change":
                        errors.append(abs(table - fold["heldMargins"][t + 1] * 1e-6))
                else:
                    row = saved["trials"][str(n)]["rows"][key]
                    errors.extend(
                        [
                            abs(fixed - row[9]),
                            abs(table - row[5]),
                            abs(free - limits["rows"][tag][4][0]),
                        ]
                    )
                    assert [info["late"]["requests"], info["denominator"]] == limits[
                        "lateEligible"
                    ][tag]
                rows[tag] = info
    assert len(rows) == 32 and max(errors) < 2e-15
    checks = []
    for s in score.factor.seal.SCHEDULES:
        change, whole = [
            rows[f"3456/shifted/{s}/{k}"]["total"]["topShare"]
            for k in ("change", "all")
        ]
        checks.append(change > 0.5 and change > whole)
    doc = {
        "run": 4064,
        "registration": "58e3ae3f",
        "sources": [sha(cross.PATH), sha(cross.SOURCE), sha(ref), sha(old)],
        "gain": ["fixed", "table", "oracle"],
        "contributions": ["mass", "fixedSum", "tableSum", "oracleSum"],
        "rows": rows,
        "maxError": max(errors),
        "prediction": checks,
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
