"""R2160. Compare the retrained selection to eight policies at the same readout."""

import json
import sys

import numpy as np
import rtm_carry_online_current_conditional_delayed as trial
import torch

score = trial.trial.score
review = score.review


def report(lock):
    assert trial.model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        source = str(f["source"])
        data = trial.decisions(source)
        assert tuple(f["names"]) == trial.NAMES
        for k, v in data.items():
            np.testing.assert_array_equal(v, f[k])
        pred = f["forecast"]
        errors = f["errors"]
    assert errors.shape == (216,) and errors.max() < 1e-9
    assert pred.shape == (9, 384, 9, 64)
    return compare(2160, lock, source, trial.NAMES, data, pred, errors)


def compare(run, lock, source, names, data, pred, errors):
    assert (
        len(set(names))
        == len(names)
        == len(pred)
        == len(data["start"])
        == len(data["choices"])
    )
    assert names[0] == "internal"
    raw, masks = review.previous.risks(pred)
    net = review.paid(raw[None], data["start"])[0]
    draws = review.paired.draws()
    primary = {}
    rates = {}
    for i, k in enumerate(names):
        choices = data["choices"][i]
        rates[k] = {
            "call": float(((choices >= 0) @ review.select.WEIGHT).mean()),
            "changed": float(
                ((choices != data["choices"][0]) @ review.select.WEIGHT).mean()
            ),
        }
        if i:
            row = review.previous.contrast(raw[i] - raw[0], draws, masks)
            row["net"] = review.paired.estimate(net[i] - net[0], draws, masks["all"])
            primary[k] = row
    gates = score.gates(primary, rates["relationOff"]["changed"])
    return {
        "run": run,
        "source": lock,
        "decisions": source,
        "names": list(names),
        "price": review.PRICE,
        "draws": len(draws),
        "auditMax": float(errors.max()),
        "auditPaths": len(errors),
        "brier": raw.mean((1, 2, 3)).tolist(),
        "costAdjusted": net.mean((1, 2, 3)).tolist(),
        "primary": primary,
        "rates": rates,
        "gates": gates,
        "pass": all(gates.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
