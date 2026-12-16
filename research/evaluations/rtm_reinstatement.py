"""R776. Reversible trust starting from a skeptical prior, including false re-entry."""

import numpy as np
import rtm_regime_orders as orders
import torch

from rtm_model.revision_evidence import digest

regime, pop, b, trial = orders.regime, orders.pop, orders.b, orders.trial
ret = regime.ret


def posterior(r):
    return r / (r + 9 * (1 - r))


def check(groups, run, records):
    trial.select_fixture(run)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    scope = groups[0]
    source, inputs, _ = ret.rel.checks.causes.primary(weights, scope, blind=True)
    ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
    for j, s in enumerate([scope, groups[3 if run == 747 else 5]]):
        first = ret.histories(weights, s, None)[j]
        trace = pop.regions.mis.replay(first, weights.prior, inputs[2], ledger, trust=0.1).numpy()
        np.testing.assert_allclose(trace[:, 4], posterior(records[0, j, :, 3]), atol=1e-10, rtol=0)
        np.testing.assert_allclose(trace[:, 2], pop.estimate(records[0, j], 0.1), atol=1e-10, rtol=0)


def study(records, y):
    a, c, _, r = np.moveaxis(records, -1, 0)
    assert a.shape == (32, 2, 64) and y.shape == (32, 64)
    q = posterior(r)
    mask = q > 0.8
    entry = mask.any(-1)
    scores = {
        "continuous": c + q * (a - c),
        "fixed": c + 0.1 * (a - c),
        "threshold": np.where(mask, a, c),
        "ignore": c,
    }
    losses = {k: ((v - y[:, None, :]) ** 2).mean(2) for k, v in scores.items()}
    res = {}
    for j, key in enumerate(["original", "swapped"]):
        steps = np.argmax(mask[:, j], axis=1)[entry[:, j]] + 1
        res[key] = {
            "everHigh": int(entry[:, j].sum()),
            "medianFirstHigh": float(np.median(steps)) if len(steps) else None,
            "highRequests": int(mask[:, j].sum()),
            "brier": {k: float(v[:, j].mean()) for k, v in losses.items()},
        }
    passed = res["original"]["everHigh"] >= 8
    idx = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(77601).integers(0, 2, (10000, 2, 2, 8))
    panel = idx[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    for key, mix in (("matched", 0.1), ("shift", 0.5)):
        weighted = {k: v @ np.array([mix, 1 - mix]) for k, v in losses.items()}
        gain = weighted["ignore"] - weighted["continuous"]
        ci = np.quantile(gain[panel].mean(1), [0.025, 0.975]).tolist()
        res[key] = {
            "brier": {k: float(v.mean()) for k, v in weighted.items()},
            "gain": float(gain.mean()),
            "interval": ci,
        }
        passed = passed and float(gain.mean()) >= 0.0005 and ci[0] > 0
    return res | {"pass": passed}


def main():
    torch.set_num_threads(1)
    result = {"run": 776, "newTargets": 0}
    for run, name in [(747, "budget"), (756, "regime")]:
        archive = b.fresh.read(orders.ROOT / f"rtm-autoresearch-{run}-{name}-evidence.json.gz")
        assert digest(archive["sealed"]) == archive["seal"]
        data = archive["sealed"]["data"]
        if run == 747:
            records = np.asarray(pop.regions.paths(data))
            labels = pop.observed(archive)
        else:
            records, labels, _ = orders.read()
        check(data["groups"][str(run)], run, records)
        result[str(run)] = study(records, labels) | {"seal": archive["seal"]}
    result["advance"] = all(result[str(run)]["pass"] for run in [747, 756])
    b.decoder.print_report(result)


if __name__ == "__main__":
    main()
