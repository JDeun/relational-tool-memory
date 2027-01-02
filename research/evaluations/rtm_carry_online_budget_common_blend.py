"""R3905-3912. Compare history-specific RTM to a cross-fitted, constant convex blend."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_correction_score as study
import torch

score = study.score
cross = study.training.cross
PATH = cross.ROOT / "rtm-autoresearch-3904-correction-score.json"
SEEDS = tuple(range(391201, 391207))
NAMES = (
    "internal",
    "direct",
    "relationOff",
    "F",
    "first",
    "common",
    "fixedOnly",
    "tableOnly",
    "fixedTable",
)
IDS = [0, 1, 5, 9, 10]


def fit():
    assert study.previous.sha(cross.PATH) == study.training.LOCK
    doc = json.loads(cross.PATH.read_text())
    parts, _ = cross.minimum.objectives()
    contributions = []
    for i, (keys, d, r, m) in enumerate(parts):
        row = doc["folds"][i // 2]
        assert row["excluded"] == i // 2 and i // 2 not in row["training"]
        slope = np.array(row["beta"])[keys[4]]
        contributions.append((np.stack([d, d * slope]), r, m[0] / 5))
    x, y, w = [np.concatenate(z, axis=-1) for z in zip(*contributions, strict=True)]
    a = (x * w) @ x.T
    b = x @ (y * w)
    assert np.linalg.eigvalsh(a).min() > 0

    def gain(u):
        return (2 * b - a @ u) @ u

    def edge(p, q):
        d = q - p
        step = np.clip((b - a @ p) @ d / (d @ a @ d), 0, 1)
        return p + step * d

    p, q, r = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    edges = [edge(p, q), edge(p, r), edge(q, r)]
    options = edges.copy()
    interior = np.linalg.solve(a, b)
    if interior.min() >= 0 and interior.sum() <= 1:
        options.append(interior)
    best = max(options, key=gain)
    solution = np.stack([best, *edges])
    assert solution.min() >= 0 and solution.sum(1).max() <= 1
    # A supporting plane at the optimum bounds all three vertices and their hull.
    certificate = 2 * (np.stack([p, q, r]) - best) @ (b - a @ best)
    assert certificate.max() < 1e-8
    literal = (y**2 - (y - solution @ x) ** 2) @ w
    np.testing.assert_allclose(literal, [gain(u) for u in solution], rtol=0, atol=1e-8)
    expected = np.mean([row["heldMargins"][0] for row in doc["folds"]])
    assert abs(gain(r) - gain(q) - expected) < 1e-8
    return solution, {
        "pairs": solution.tolist(),
        "gainMicro": literal.tolist(),
        "vertexBoundsMicro": certificate.tolist(),
        "fixedMicro": float(gain(q)),
        "tableMicro": float(gain(r)),
    }


def report(check):
    pairs, train = fit()
    _, features, old, rates, hashes = study.load(check)
    ref = None if check else json.loads(PATH.read_text())
    if ref:
        assert (
            ref["weights"] == hashes
            and ref["run"] == 3904
            and ref["crossFit"] == study.training.LOCK
        )
    lookup = json.loads(study.TABLE.read_text())
    table = np.array(lookup["development"]["direction"]["beta"])
    previous = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errs = np.concatenate([previous, f["grid"][None, ..., 5, 0]])
    rows = {}
    audit = []
    samples = []
    labels = []
    point = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, v, *_ = panel
        assert n == meta[0] == score.factor.RUNS[i]
        num, lock = score.factor.alignment.SOURCES[i]
        source = cross.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert study.previous.sha(source) == lock
        with np.load(source) as z:
            u = z["steps"][:, 5] + 2
        ab = score.study.cross_predictions(i)[0]
        differences = []
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            base, err = study.effects(features, panel, old, rates, i, t, table)
            audit.append(err)
            now = np.arange(64)
            last = np.maximum(u[:, None], np.where(now >= v[:, None], v[:, None], -1))
            age = now - last
            stage = last > u[:, None]
            delta = ab[t] + 0.8 * (q[t] - ab[t]) - p[t]
            assert not np.where(age[:, None] < 0, delta, 0).any()
            idx = 2 * (64 * stage + age.clip(0))[:, None] + (delta > 0)
            b = table[idx]
            error = y[:, None] - p[t]
            raw = error**2 - (error - b * delta) ** 2
            audit.append(abs(w[t, ..., None] * (raw - base[5])).max())
            extra = np.stack(
                [error**2 - (error - (a + c * b) * delta) ** 2 for a, c in pairs]
            )
            g = np.concatenate((base[IDS], extra))
            differences.append((g[0] - g[5]).mean(-1))
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, sl] * w[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    k = f"{env}/{schedule}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    if ref:
                        audit.append(
                            abs(
                                row[:5]
                                - np.array(ref["trials"][str(n)]["rows"][k])[IDS]
                            ).max()
                        )
                    rows[f"{n}/{k}"] = row.tolist()
        for j, env in enumerate(("usual", "shifted")):
            cols = []
            for t, schedule in enumerate(score.factor.seal.SCHEDULES):
                k = f"{n}/{env}/{schedule}/all"
                blocks = []
                for h in range(j * 128, (j + 1) * 128, 32):
                    sl = slice(h, h + 32)
                    e, d = errs[i, t, sl], differences[t][None, sl]
                    x = score.study.joint.group(e, d, w[t, sl]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, d), atol=1e-14, rtol=0
                    )
                    blocks.append(x)
                col = np.concatenate(blocks).ravel()
                audit.append(abs(col.mean() - (rows[k][0] - rows[k][5])))
                cols.append(col)
                labels.append(k)
            paired = np.column_stack(cols)
            draws = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, np.full(32, 1 / 32), (20000, 4)
            )
            samples.append(draws.reshape(20000, 128) @ paired / 128)
            point.extend(paired.mean(0))
    assert len(rows) == 72 and len(labels) == 12 and max(audit) < 2e-15
    matrix = np.column_stack(samples)
    point = np.array(point)
    critical, lo = score.study.joint.simultaneous.simultaneous(point, matrix)
    if check:
        print("Common blend check", train, max(audit))
        return
    if lo is not None:
        sd = matrix.std(0, ddof=1)
        np.testing.assert_allclose(
            lo,
            point - sd * np.percentile(((matrix - point) / sd).max(1), 95),
            rtol=0,
            atol=1e-15,
        )
    wins = int((point > 0).sum())
    means = np.array([rows[k] for k in labels]).reshape(3, 4, -1).mean(1)
    ok = bool(ref["pass"] and wins >= 8 and (means[:, 0] > means[:, 5]).all())
    doc = {
        "run": 3912,
        "registration": "8495bae9",
        "source": study.previous.sha(PATH),
        "training": train,
        "methods": NAMES,
        "rows": rows,
        "labels": labels,
        "means": means.tolist(),
        "draws": 20000,
        "seeds": SEEDS,
        "critical": critical,
        "contrasts": point.tolist(),
        "lower": None if lo is None else lo.tolist(),
        "wins": wins,
        "maxError": float(max(audit)),
        "pass": ok,
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
