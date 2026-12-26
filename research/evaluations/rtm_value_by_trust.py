"""R760. Measure same-step incremental confirmation value at pre-response trust."""

from pathlib import Path

import numpy as np
import rtm_regime_trial as regime
import torch

from rtm_model.revision_evidence import digest

b, trial, ret = regime.b, regime.trial, regime.ret


def collect(archive, weights):
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    labels = regime.pop.observed(archive)
    result = []
    for run in b.RETRIEVAL:
        trial.select_fixture(run)
        groups = data["groups"][str(run)]
        priors = {(s["split"], s["group"]): ret.histories(weights, s, None) for s in groups}
        for scope in groups:
            n = len(result)
            split, g = scope["split"], scope["group"]
            source, inputs, _ = ret.rel.checks.causes.primary(weights, scope, blind=True)
            ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
            pairs = []
            for prefix, first in (("original_", priors[split, g][0]), ("swapped_", priors[split, (g + 3) % 8][1])):
                path, before = regime.trace(first, weights.prior, inputs[2], ledger)
                for i, reply in ledger.items():
                    p, a, c = before[i]
                    memory = torch.lerp(c, a, p)
                    prior = float(memory[1::2].sum())
                    expected = ret.rel.learn.noise.value(memory, 1, 0.01)
                    updated = float(regime.delayed.conditional(memory)[reply])
                    assert abs(updated - path[i, 2]) < 1e-10
                    assert abs(updated - data["cases"][64 * n + i]["direct"][prefix + "half"]) < 1e-10
                    y = labels[n, i]
                    pairs.append([p, expected, (prior - y) ** 2 - (updated - y) ** 2, abs(path[i, 3] - p)])
            result.append(pairs)
    return np.asarray(result)


def audit(values):
    assert values.shape == (32, 16, 4)
    trust, expected, gain, movement = np.moveaxis(values, -1, 0)
    low, high = trust < 0.2, trust > 0.8
    middle = ~(low | high)
    idx = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(76001).integers(0, 2, (10000, 2, 2, 8))
    panels = idx[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    table = {}
    samples = {}
    for name, mask in (("ignore", low), ("hold", middle), ("use", high), ("extremes", low | high)):
        counts = mask.sum(1)
        total = counts[panels].sum(-1)
        subtotal = (gain * mask).sum(1)[panels].sum(-1)
        scores = np.divide(subtotal, total, out=np.full(len(total), np.nan), where=total > 0)
        samples[name] = scores
        table[name] = {
            "cases": int(mask.sum()),
            "scopes": int((counts > 0).sum()),
            "expected": float(expected[mask].mean()),
            "gain": float(gain[mask].mean()),
            "movement": float(movement[mask].mean()),
            "interval": np.nanquantile(scores, [0.025, 0.975]).tolist(),
        }
    ci = np.nanquantile(samples["hold"] - samples["extremes"], [0.025, 0.975]).tolist()
    diff = table["hold"]["gain"] - table["extremes"]["gain"]
    ok = all(table[key]["cases"] >= 64 and table[key]["scopes"] >= 8 for key in ("hold", "extremes"))
    return {
        "run": 760,
        "targets": 256,
        "conditions": table,
        "difference": diff,
        "interval": ci,
        "advance": ok and diff >= 0.002 and ci[0] > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-747-budget-evidence.json.gz"))
    b.decoder.print_report(audit(collect(archive, b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS))))
