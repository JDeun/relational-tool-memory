"""R1152. Separate prediction restoration from accuracy after one verification."""

import argparse

import numpy as np
import rtm_age_history_match as check
import torch

audit, test = check.audit, check.test
study = audit.study
LOCK = "b50bbd9ddecfc98c48cf8c12ffbbe039151b4350b78c5fcf8f7055eab4e16290"


def forecasts(w, x, later, row):
    post, p, choices = check.decide(w, check.cases(x))
    np.testing.assert_array_equal(p, row["p"])
    methods = {"trust": post[:, 0], "mixed": (post * p[..., None]).sum(1)}
    clean = np.broadcast_to(post[0, 0], post[:, 0].shape)
    for k, position in choices.items():
        np.testing.assert_array_equal(position, row["test"][k])
        matched = position != np.arange(17)
        methods[k] = check.combine(post, p, position, matched)
        np.testing.assert_allclose(
            methods[k][~matched], clean[~matched], rtol=0, atol=1e-12
        )
        if k == "variance":
            methods["correctOnly"] = np.where(matched[:, None], post[:, 0], clean)
    ignored = audit.replay(w, np.full((16, 2), 0.5))[0]
    methods.update(
        {
            "neutral": np.broadcast_to(ignored, clean.shape),
            "clear": np.broadcast_to(audit.PRIOR, clean.shape),
            "clean": clean,
        }
    )
    batch = np.stack(list(methods.values()))
    seq = np.broadcast_to(later, (*batch.shape[:2], 16, 2))
    rate = audit.replay(batch, seq)[2]
    return list(methods), rate


def evaluate(params, y, idx, r):
    if np.all(idx < 64):
        k = "pairs"
        actual = 2 * idx[:, None] + np.arange(2)
    else:
        assert np.all(idx >= 64)
        k = "mixed"
        actual = 64 + idx[:, None]
    ids = 64 * actual[..., None] + np.arange(64)
    values = {}
    for name, z in params.items():
        pred = study.curve.value(tuple(v[ids] for v in z), r[..., None, None])
        assert pred.shape[:3] == (9, 17, 16)
        for metric, ref in (("reconstruction", pred[-1:]), ("brier", y[ids])):
            v = ((pred - ref) ** 2).mean((-1, -2, -3))
            values[metric + "_" + name] = np.stack((v[:, 0], v[:, 1:].mean(1)), 1)
    return k, values


def summarize(records, names):
    assert len(records) == 64
    result = {}
    passed = True
    for key in records[0]:
        avg = np.stack([v[key] for v in records]).mean(0)
        raw = dict(zip(names, avg, strict=True))
        gap = raw["trust"] - raw["variance"]
        threshold = None
        if gap[0] != gap[1] and min(gap) <= 0 <= max(gap):
            threshold = float(gap[0] / (gap[0] - gap[1]))
        loss = {k: float(v.mean()) for k, v in raw.items()}
        rivals = {k: v for k, v in loss.items() if k not in ("clean", "variance")}
        best = min(rivals, key=rivals.get)
        passed = passed and loss["variance"] < rivals[best]
        result[key] = {
            "byDamage": avg.tolist(),
            "loss": loss,
            "bestOther": best,
            "gainVsTrust": gap.tolist(),
            "tie": threshold,
        }
    return {"pass": bool(passed), "metrics": result}


def report(model):
    doc = test.b.fresh.read(check.PATH)
    assert test.digest(doc) == LOCK and doc == check.prepare()
    plans = test.b.fresh.read(study.archive(None))
    assert test.digest(plans) == doc["source"]
    key, _, _, internal = study.source(model)
    params = study.source(None)[3] | internal
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    entries = {"pairs": [], "mixed": []}
    for row, (plan, start, w, x, later, idx) in zip(
        doc["rows"], audit.blocks(plans), strict=True
    ):
        names, rates = forecasts(w, x, later, row)
        assert names[-1] == "clean"
        ref = np.array(plan["layouts"]["blocked"]["rates"]["forget"])[idx]
        np.testing.assert_allclose(
            rates[-1], np.broadcast_to(ref, (17, 16)), rtol=0, atol=1e-12
        )
        k, values = evaluate(params, y, idx, rates)
        entries[k].append(values)
    tables = {k: summarize(v, names) for k, v in entries.items()}
    return {
        "run": 1152,
        "heldTargets": 12288,
        "newTargets": 0,
        "model": model,
        "source": key,
        "choices": LOCK,
        "names": names,
        "columns": ["intact", "damaged"],
        "pass": all(v["pass"] for v in tables.values()),
        **tables,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    test.b.decoder.print_report(report(parser.parse_args().model))
