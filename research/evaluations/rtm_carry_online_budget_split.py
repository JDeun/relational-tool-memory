"""R3473–3480. Decompose Brier gain into global reliance and request dependence."""

import json

import numpy as np
import rtm_carry_online_budget_trial_checks as audit
import torch

seal = audit.seal
reader = seal.frozen
cause = reader.cause
NAMES = ("internal", "direct", "mlp", "linearized")
IDS = [reader.METHODS.index(k) for k in NAMES]
PRIOR = "7cb41e5a711da66b66396a7723e7d7ff641be0f2d3f9009c2c2e2a63bb090d61"


def panels():
    d, docs = cause.validate()
    raw = [cause.read(s, docs)[:2] for s in reader.SEEDS]
    initial, last = map(np.stack, zip(*raw, strict=True))
    ref = json.loads(reader.SCORE.read_text())["average"]["rows"]
    for r, n in enumerate((3086, 3246)):
        i = r + 5
        rows = {
            k.removeprefix(str(n) + "/"): dict(zip(reader.METHODS, v, strict=True))
            for k, v in ref.items()
            if k.startswith(str(n) + "/")
        }
        yield (
            n,
            d["first"][i],
            d["second"][i],
            d["weight"][i, :, 0],
            d["targets"][i],
            d["nextStep"][i],
            initial[:, :, r],
            last[:, :, r],
            rows,
        )
    assert seal.sha(audit.PATH) == PRIOR
    items, key, doc = seal.load()
    prior = json.loads(audit.PATH.read_text())
    assert prior["seal"] == key
    labels = []
    for item in items:
        v = item["version"]
        file = seal.target(v)
        assert prior["sources"][str(v)] == seal.sha(file)
        labels.append(audit.trial.decode(item, seal.panel.b.fresh.read(file), key)[0])
    yield (
        3456,
        doc["one"],
        doc["two"],
        doc["prob"],
        np.concatenate(labels),
        doc["steps"][:, 6],
        doc["first"],
        doc["last"],
        {k: v["mean"] for k, v in prior["rows"].items()},
    )


def decompose(p, q, w, y, step, first, last, ref):
    assert p.shape == q.shape == (128, 9, 64) and first.shape == last.shape == (
        5,
        6,
        128,
        9,
    )
    assert w.shape == (128, 9)
    delta = q - p
    y = y[:, None, :]
    a = w[..., None] * delta**2
    b = 2 * w[..., None] * (y - p) * delta
    norm = 128 * 64
    A, B = a.sum() / norm, b.sum() / norm
    assert A > 0
    optimum = float(np.clip(B / (2 * A), 0, 1))

    def actual(rate):
        z = p + rate * delta
        return (w[..., None] * ((p - y) ** 2 - (z - y) ** 2)).sum() / norm

    def common(c):
        return c * (B - c * A)

    errors = [
        abs(actual(1.0) - ref["full"]),
        abs(actual(0.2) - ref["common20"]),
        abs(actual(optimum) - common(optimum)),
    ]
    methods = {}
    late = np.arange(64) >= step[:, None, None]
    for name, i in zip(NAMES, IDS, strict=True):
        rates = np.where(late, last[:, i, :, :, None], first[:, i, :, :, None])
        center = (a * rates).sum() / (a.sum() * 5)
        assert 0 <= center <= 1
        diff = rates - center
        alignment = (b * diff).sum() / (norm * 5)
        spread = (a * diff**2).sum() / (norm * 5)
        extra = alignment - spread
        predicted = common(center) + extra
        gain = np.mean([actual(x) for x in rates])
        errors.extend(
            [
                abs((a * diff).sum() / (norm * 5)),
                abs(gain - ref[name]),
                abs(gain - predicted),
                abs(actual(center) - common(center)),
            ]
        )
        methods[name] = {
            "center": float(center),
            "common": float(common(center)),
            "gain": float(gain),
            "alignment": float(alignment),
            "spread": float(spread),
            "extra": float(extra),
        }
    assert max(errors) < 1e-15
    return {
        "a": float(A),
        "b": float(B),
        "optimum": optimum,
        "oracle": float(common(optimum)),
        "methods": methods,
        "error": float(max(errors)),
    }


def aggregate(records):
    A = np.mean([x["a"] for x in records])
    B = np.mean([x["b"] for x in records])
    optimum = np.clip(B / (2 * A), 0, 1)
    means = {}
    for name in NAMES:
        cells = [x["methods"][name] for x in records]
        means[name] = {
            k: float(np.mean([c[k] for c in cells]))
            for k in ("common", "gain", "extra", "spread", "alignment")
        }
        means[name]["pooledCenter"] = float(
            sum(c["center"] * r["a"] for c, r in zip(cells, records, strict=True))
            / (len(records) * A)
        )
    gap = {
        k: means["internal"][k] - means["direct"][k]
        for k in ("common", "gain", "extra")
    }
    assert abs(gap["gain"] - gap["common"] - gap["extra"]) < 1e-15
    return {
        "commonOptimum": float(optimum),
        "commonOracle": float(optimum * (B - optimum * A)),
        "averages": means,
        "internalMinusDirect": gap,
    }


def report():
    rows = {}
    runs = {}
    for n, p, q, w, y, step, first, last, ref in panels():
        block = {}
        for j, env in enumerate(("usual", "shifted")):
            s = slice(128 * j, 128 * (j + 1))
            for t, schedule in enumerate(seal.SCHEDULES):
                tag = f"{env}/{schedule}/all"
                block[f"{n}/{tag}"] = decompose(
                    p[t, s],
                    q[t, s],
                    w[t, s],
                    y[s],
                    step[s],
                    first[:, :, t, s],
                    last[:, :, t, s],
                    ref[tag],
                )
        rows.update(block)
        runs[n] = aggregate(list(block.values()))
    assert len(rows) == 12
    gap = runs[3456]["internalMinusDirect"]
    assert gap["gain"] > 0
    return {
        "run": 3480,
        "source": PRIOR,
        "prior": seal.sha(reader.SCORE),
        "rows": rows,
        "runs": runs,
        "maxError": max(v["error"] for v in rows.values()),
        "commonShare": gap["common"] / gap["gain"],
        "higherEarlier": all(
            runs[n]["commonOptimum"] > runs[3456]["commonOptimum"] for n in (3086, 3246)
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
