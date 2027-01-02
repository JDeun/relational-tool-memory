"""R1857. Identify the value of the actual historical answer at fixed decisions."""

import json

import numpy as np
import rtm_trust_analog_benefit_cross as cross
import torch

fit, prior, study = cross.fit, cross.prior, cross.study


def costs(ctx, s, p, hit, y, coef):
    mass = fit.fit.calibrated(ctx, torch.from_numpy(s)).numpy()
    cases = fit.cases(mass, p, 0.1)
    factual, now = study.apply(cases, coef, hit)
    wrong, again = study.apply(cases, coef, ~hit)
    restored, repeat = study.apply(cases, coef, hit)
    np.testing.assert_array_equal(now, again)
    np.testing.assert_array_equal(now, repeat)
    np.testing.assert_array_equal(restored, factual)
    before = []
    for x, h, _ in cases:
        ph = x[..., 2]
        np.testing.assert_allclose(
            (1 - ph) * h[0] + ph * h[1], x[..., 4], atol=1e-12, rtol=0
        )
        before.append(x[..., 4])
    hidden = np.where(now, factual, np.stack(before))
    np.testing.assert_array_equal(wrong[now], factual[now])
    np.testing.assert_array_equal(hidden[now], factual[now])

    def error(predict):
        return cross.mean((predict - y.ravel()) ** 2)

    return {
        "current": cross.mean(now),
        "actual": error(factual),
        "masked": error(hidden),
        "inverted": error(wrong),
    }


def compare(cost, sel, stage, draws, ref, rate):
    actual = cost["actual"]
    base = float(actual[sel].mean())
    current = float(cost["current"][sel].mean())
    assert abs(base - ref["brier"]) < 1e-12 and abs(rate - current) < 1e-12
    result = {"actual": base, "historicalRate": 1 - current}
    for field in ("masked", "inverted"):
        d = cost[field] - actual
        gain = prior.phase.grade.source.grade.compare(d[sel].mean(1), draws)
        del gain["better"]
        gain["onHistorical"] = gain["gain"] / (1 - current) if current < 1 else None
        gain["byStage"] = {}
        for t in range(5):
            take = (stage == t) & sel[:, None]
            if take.any():
                assert abs(actual[take].mean() - ref["byStage"][str(t)]["tool"]) < 1e-12
                gain["byStage"][str(t)] = float(d[take].mean())
        result[field] = gain
    return result


def report():
    sha = fit.mem.data.seal.sha
    path = fit.mem.data.root / "rtm-autoresearch-1855-benefit.json"
    assert sha(path) == cross.REF and sha(fit.PATH) == cross.LOCK
    assert sha(fit.run.PATH) == study.source.LOCK and sha(fit.fit.PATH) == fit.run.LOCK
    assert sha(fit.mem.PATH) == fit.run.learn.exp.LOCK
    ref = json.loads(path.read_text())["panels"]["mixture"]
    rows, ytrain = fit.mem.inputs()
    draws = prior.phase.grade.source.grade.score.draws()
    panels = {}
    with (
        np.load(fit.PATH, allow_pickle=False) as train,
        np.load(fit.run.PATH, allow_pickle=False) as f,
        np.load(fit.fit.PATH, allow_pickle=False) as old,
        np.load(fit.mem.PATH, allow_pickle=False) as bank,
    ):
        params = study.validate(train)
        for key, y, valid, stage in prior.phase.phases():
            s, p, hit = prior.verify(f, old, key, rows, ytrain, bank)
            ctx = fit.fit.context(rows[key])
            data = {
                k: costs(ctx, v, p, hit, y, c)
                for k, v, c in zip(study.ARMS, s, params, strict=True)
            }
            for i, period in enumerate(("usual", "shifted")):
                name = key + "_" + period
                panels[name] = {}
                first = ref[name]["0.1"]
                for label, m in (("matched", valid), ("mismatch", ~valid)):
                    sel = m & (np.arange(256) // 128 == i)
                    panels[name][label] = {
                        k: compare(
                            val,
                            sel,
                            stage,
                            draws,
                            first[label][k + "_ridge"],
                            first["currentRate"][label][k + "_ridge"],
                        )
                        for k, val in data.items()
                    }
    return {
        "run": 1857,
        "reference": cross.REF,
        "training": cross.LOCK,
        "development": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
