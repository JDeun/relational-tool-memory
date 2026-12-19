"""Paired one-sided tests of one candidate against registered alternatives."""

import numpy as np
import rtm_carry_online_budget_retreat_score as source

score = source.score


def evaluate(methods, seeds, compute, validate):
    assert methods[0] == "internal" and len(methods) == len(set(methods))
    count = 12 * (len(methods) - 1)
    prefixes = []
    err = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        err = np.concatenate([err, f["grid"][None, ..., 5, 0]])
    rows = {}
    points, draws, keys, audit = [], [], [], []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        w = panel[3]
        blocks = [[], []]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            g, check_prefix = compute(panel, i, t)
            assert g.shape == (len(methods), 256, 9, 64)
            prefixes.append(check_prefix)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                values = (g[:, sl] * w[t, sl, :, None]).sum(-2)

                for part, mask in meta[2].items():
                    tag = f"{env}/{s}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    audit.append(validate(f"{n}/{tag}", row))
                    rows[f"{n}/{tag}"] = row.tolist()
                jack = []
                for h in range(sl.start, sl.stop, 32):
                    b = slice(h, h + 32)
                    diff = (g[:1, b] - g[1:, b]).mean(-1)
                    e = err[i, t, b]
                    x = score.study.joint.group(e, diff, w[t, b]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff), atol=2e-14, rtol=0
                    )
                    jack.append(x)
                pseudo = np.concatenate(jack)
                full = np.array(rows[f"{n}/{env}/{s}/all"])
                audit.append(float(abs(pseudo.mean(0) - (full[0] - full[1:])).max()))
                blocks[j].append(pseudo)
        for j, env in enumerate(("usual", "shifted")):
            data = np.column_stack(blocks[j])
            ns = np.random.default_rng(seeds[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            draws.append(ns.reshape(20000, 128) @ data / 128)
            points.extend(data.mean(0))
            keys.extend(
                f"{n}/{env}/{s}/{m}"
                for s in score.factor.seal.SCHEDULES
                for m in methods[1:]
            )
    assert len(set(keys)) == count and len(rows) == 72 and max(audit) < 2e-15
    sample = np.column_stack(draws)
    point = np.array(points)
    se = sample.std(0, ddof=1)
    assert sample.shape == (20000, count)
    critical, lower = score.study.joint.simultaneous.simultaneous(point, sample)
    tests = {}
    for i, k in enumerate(keys):
        prefix, m = k.rsplit("/", 1)
        row = rows[prefix + "/all"]
        assert abs(point[i] - (row[0] - row[methods.index(m)])) < 2e-15
        tests[k] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lower is None else float(lower[i]),
        }
    guards = np.array([v for k, v in rows.items() if not k.endswith("/all")])
    assert guards.shape == (60, len(methods))
    losses = (guards < 0).sum(0).tolist()
    wins = {
        m: sum(v["mean"] > 0 for k, v in tests.items() if k.endswith("/" + m))
        for m in methods[1:]
    }
    positive = sum(v["lower"] is not None and v["lower"] > 0 for v in tests.values())
    return {
        "prefix": prefixes,
        "methods": methods,
        "seeds": seeds,
        "draws": 20000,
        "critical": critical,
        "tests": tests,
        "rows": rows,
        "wins": wins,
        "losses": losses,
        "positive": positive,
        "pass": positive == count and losses[0] == 0,
        "maxError": max(audit),
    }
