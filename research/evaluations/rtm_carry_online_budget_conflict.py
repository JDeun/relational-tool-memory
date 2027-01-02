"""R3561–3568. Gate the between-cause update on observable directional conflict."""

import json

import numpy as np
import rtm_carry_online_budget_minimax as minimax
import rtm_carry_online_budget_selective as selected
import torch

study = selected.study
factor = study.factor
NAMES = (*selected.NAMES, "full")
SOURCE = factor.ROOT / "rtm-autoresearch-3560-selective.json"
RULES = ("keep", "dropConflict", "dropOther", "dropBoth")


def coefficients(panel, cross, t):
    _, a, b, _, y, step, first, last, _ = panel
    p = a[t]
    start = cross[0, t]
    d = b[t] - start
    u = start - p
    conflict = (u * d < 0) & (abs(u) > 1e-12) & (abs(d) > 1e-12)
    after = np.arange(64) >= step[:, None, None]
    base = (p - y[:, None]) ** 2 - (start - y[:, None]) ** 2
    linear = 2 * (y[:, None] - start) * d
    square = d**2
    coeff = np.zeros((7, 5, *p.shape))
    coeff[:, 0] = base
    for rates, mask in ((first[:, :, t], ~after), (last[:, :, t], after)):
        x = np.concatenate([rates, np.ones_like(rates[:, :1])], axis=1)
        for j, part in enumerate((conflict, ~conflict)):
            live = part & mask
            coeff[:, 1 + j] += linear * live * x.mean(0)[..., None]
            coeff[:, 3 + j] += square * live * (x * x).mean(0)[..., None]
    # Independently evaluate both hard decisions on individual seed predictions.
    for j, keep in enumerate((~conflict, conflict)):
        directly = np.zeros((6, *p.shape))
        for f, l in zip(first[:, :, t], last[:, :, t], strict=True):
            rate = np.where(after, l[..., None], f[..., None])
            pred = start + rate * d * keep
            directly += (p - y[:, None]) ** 2 - (pred - y[:, None]) ** 2
        np.testing.assert_allclose(
            directly / 5,
            coeff[:6, 0] + coeff[:6, 2 - j] - coeff[:6, 4 - j],
            atol=1e-15,
            rtol=0,
        )
    return coeff, conflict


def rules(rows):
    c, b, d, a, e = np.moveaxis(rows, -1, 0)
    return np.stack([c + b + d - a - e, c + d - e, c + b - a, c], axis=-2)


def table(r, panel, meta, cross, ref, parts):
    n, _, _, w, *_ = panel
    rows = {}
    conflict = []
    omit = []
    errors = []
    for t, s in enumerate(factor.seal.SCHEDULES):
        coeff, mask = coefficients(panel, cross, t)
        values = np.einsum("mkhpt,hp->mkht", coeff, w[t])
        conflict.append(float((mask * w[t, :, :, None]).sum() / (256 * 64)))
        if n == 3456:
            with np.load(study.prior.reader.PATH) as f:
                weight = study.old.reweight(f["grid"][t, ..., 5, 0], w[t])
            omit.append(np.einsum("mkhpt,hp->mk", coeff, weight) / (256 * 64))
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * j + 128)
            for name, keep in meta[2].items():
                tag = f"{env}/{s}/{name}"
                v = values[:, :, sl][:, :, keep[sl]].mean(-1)
                rows[tag] = v
                result = rules(v)
                errors.extend(abs(result[0, :6] - ref["rows"][tag][1]))
                errors.append(abs(result[0, 6] - parts["rows"][tag][0]))
                errors.extend(abs(result[3] - parts["rows"][tag][1]))
    full, guards = [
        np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
        for flag in (True, False)
    ]
    assert full.shape == (4, 7, 5) and guards.shape == (20, 7, 5)
    avg = full.mean(0)
    original = np.array([ref["rows"][k][0][0] for k in rows if k.endswith("/all")])
    wins = (rules(full)[:, 1, 0] > original).sum()
    own = (rules(full)[:, 1, 0] > rules(full)[:, 0, 0]).sum()
    loss = (rules(guards) < 0).sum(0)
    standard = max(*ref["mean"][0], parts["mean"][0])
    means = rules(avg)
    passed = (
        means[1, 0] > max(standard, *means[1, 1:]) and loss[1, 0] <= ref["losses"][0][0]
    )
    reduced = None
    threshold = None
    if omit:
        reduced = np.mean(omit, axis=0)
        threshold = max(*ref["omitted"][0], parts["omitted"][0])
        passed = passed and rules(reduced)[1, 0] > ref["omitted"][0][0]
    return (
        {
            "trial": factor.RUNS[r],
            "mean": means.tolist(),
            "losses": loss.tolist(),
            "cutoff": standard,
            "wins": int(wins),
            "vsCause": int(own),
            "pass": bool(passed),
            "conflictMass": conflict,
            "omitted": rules(reduced).tolist() if omit else None,
            "omittedCutoff": threshold,
            "rows": {k: rules(v).tolist() for k, v in rows.items()},
        },
        avg,
        reduced,
        errors,
    )


def report():
    assert (
        factor.seal.sha(SOURCE)
        == "1a13836cdf33c28131f12e4a16bc459b6086149be607c7bb401ad4602a14b311"
    )
    a = json.loads(SOURCE.read_text())
    b = json.loads(selected.SOURCE.read_text())
    assert a["source"] == factor.seal.sha(selected.SOURCE)
    runs = {}
    all_rows = []
    reduced = []
    errors = []
    for r, (panel, meta) in enumerate(
        zip(study.prior.panels(), study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == factor.RUNS[r]
        ref = a["trials"][str(n)]
        parts = b["trials"][str(n)]
        assert factor.seal.sha(factor.output(r)) == parts["source"]
        record, avg, omit, err = table(
            r, panel, meta, study.cross_predictions(r), ref, parts
        )
        errors.extend(err)
        runs[n] = record
        avg[:, 0] -= record["cutoff"]
        all_rows.append(avg)
        if omit is not None:
            omit[:, 0] -= record["omittedCutoff"]
        reduced.append(avg if omit is None else omit)
    assert len(errors) == 1008 and max(errors) < 1e-15
    cert = {}
    for key, rows in (("all", all_rows), ("omitted", reduced)):
        cert[key] = {
            name: minimax.certificate(data)
            for name, data in zip(NAMES, np.stack(rows, axis=1), strict=True)
        }
    wins = sum(r["wins"] for r in runs.values())
    return {
        "run": 3568,
        "methods": NAMES,
        "rules": RULES,
        "trials": runs,
        "maxError": float(max(errors)),
        "certificates": cert,
        "wins": wins,
        "pass": wins >= 8 and all(v["pass"] for v in runs.values()),
        "source": factor.seal.sha(SOURCE),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
