"""R1844. Measure conditional discrimination separately from a common odds shift."""

import json

import numpy as np
import rtm_trust_analog_phase as phase
import rtm_trust_analog_supervise as aux
import torch

LOCK = "2366e02c95001c9c1dfd859f232ecf6a443625d68de0caf7769a61f3020de783"


def events(j, s, stage):
    w = phase.tilt.factors(torch.from_numpy(s)).numpy()
    c = j.sum(-1)[..., 1:3]
    assert c.min() >= -1e-12
    c = c.clip(min=0)
    revised = c[None] * w[:, None, :, 1:3]
    a, b = revised[..., 0], revised[..., 1]
    p = np.divide(a, a + b, out=np.full_like(a, 0.5), where=a + b > 0)
    delta = np.log(w[..., 1]) - np.log(w[..., 2])
    positive = (c > 0).all(-1)
    np.testing.assert_allclose(
        np.log(a[:, positive]) - np.log(b[:, positive]),
        (np.log(c[positive][:, 0]) - np.log(c[positive][:, 1]))[None]
        + delta[:, np.nonzero(positive)[1]],
        atol=1e-12,
        rtol=0,
    )
    error = (p - (stage.ravel() == 1)) ** 2
    cost = 0.9 * error[:, 0] + 0.1 * error[:, 1]

    def marginal(x):
        assert len(x) == 8
        return (0.5 * x[0] + 0.5 * x[1:].mean(0)).reshape(stage.shape)

    return marginal(cost), marginal(delta), (c.sum(-1) == 0).sum(0).reshape(stage.shape)


def compare(stage, data, draws):
    masks = np.stack([stage == 1, stage == 2], -1)
    n = masks.sum(1)
    totals = n.sum(0)
    assert (totals > 0).all()
    denom = draws @ n
    keep = (denom > 0).all(1)
    assert keep.any()
    result = {
        "events": totals.tolist(),
        "histories": (n > 0).sum(0).tolist(),
        "skipped": int((~keep).sum()),
        "draws": len(draws),
    }

    def average(x):
        numer = (masks * x[..., None]).sum(1)
        return numer.sum(0) / totals, (draws @ numer)[keep] / denom[keep]

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    base, base_boot = average(data["q"][0])
    result["arms"] = {}
    for name, (cost, delta, zero) in data.items():
        loss, boot = average(cost)
        shift, change = average(delta)
        result["arms"][name] = {
            "undefinedDeliveries": (masks * zero[..., None]).sum((0, 1)).tolist(),
            "brier": float(loss.mean()),
            "byCause": loss.tolist(),
            "gain": float((base - loss).mean()),
            "bounds": interval((base_boot - boot).mean(1)),
            "logOddsShift": shift.tolist(),
            "midpoint": float(shift.mean()),
            "contrast": float(shift[0] - shift[1]),
            "contrastBounds": interval(change[:, 0] - change[:, 1]),
        }
    return result


def report():
    sha = phase.mem.data.seal.sha
    assert sha(phase.tilt.PATH) == phase.LOCK and sha(aux.PATH) == LOCK
    draws = phase.grade.source.grade.score.draws()
    rows, _ = phase.mem.inputs()
    panels = {}
    with (
        np.load(phase.tilt.PATH, allow_pickle=False) as old,
        np.load(aux.PATH, allow_pickle=False) as new,
    ):
        for key, _, valid, stage in phase.phases():
            j, _ = phase.tilt.causes.joint(rows[key], 0.1)
            scores = {"q": np.zeros_like(old[key][0, 1])}
            for tag, f in (("tilt", old), ("aux", new)):
                for k, x in zip(phase.tilt.ARMS, f[key], strict=True):
                    if k in ("internal", "direct", "permuted"):
                        scores[tag + "_" + k] = x[1]
            data = {k: events(j, s, stage) for k, s in scores.items()}
            for i, period in enumerate(("usual", "shifted")):
                block = panels[key + "_" + period] = {}
                for label, m in (("matched", valid), ("mismatch", ~valid)):
                    take = m & (np.arange(256) // 128 == i)
                    assert take.sum() == 64
                    chosen = {
                        k: tuple(v[take] for v in triple) for k, triple in data.items()
                    }
                    block[label] = compare(stage[take], chosen, draws)
    return {
        "run": 1844,
        "development": True,
        "rate": 0.1,
        "clean": 0.5,
        "sources": [phase.LOCK, LOCK],
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
