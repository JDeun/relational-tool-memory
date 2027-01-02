"""R5328. Preserve the direction of an early duration-sensitive correction."""

import json

import numpy as np
import rtm_carry_online_budget_group_shift as shift
import torch

from research.runtime.rtm_early_trust import EarlyTrust

REG = "94155b2bcc1d5f8b96f122558c16ca5748e87d14"
group, f = shift.group, shift.f
joint, prior, risk, base = group.joint, group.prior, group.risk, group.base
NAMES = ("early", *group.NAMES[1:6], "protected", *group.NAMES[7:])


def load(path, lock):
    assert f.pred.sha(path) == lock
    return json.loads(path.read_text())


def audit(locked, windows, blocks, t):
    archive = load(
        f.ROOT / "rtm-autoresearch-5322-observable-limit.json", shift.pairs.LOCK
    )
    raw = load(f.ROOT / "rtm-autoresearch-5315-change-factor.json", shift.limit.LOCK)
    err = 0.0
    for k, row in blocks.items():
        err = max(
            err, float(abs(row[..., 6] - np.array(locked["blocks"][k])[..., 0]).max())
        )
        x = np.array(archive["stats"][k])
        a, b = x[..., 0, :], x[..., 1, :]
        c = np.array(raw["results"][k]["stats"])[..., 0]
        expected = c + (2 * b - a * t) @ t
        err = max(err, float(abs(expected - np.array(windows[k])[..., 0]).max()))
    assert err < 1e-12, err
    return err


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5325-group-trust.json"):
    locked = load(path, shift.LOCK)
    old = load(f.ROOT / "rtm-autoresearch-5323-split-trust.json", group.LOCK)
    assert old["train"] == locked["train"] and old["test"] == locked["test"]
    models = [
        EarlyTrust(
            torch.tensor(first, dtype=torch.float64),
            torch.tensor(fit["rates"], dtype=torch.float64),
        )
        for first, fit in zip(old["trust"], locked["fit"], strict=True)
    ]
    ref = joint.prior_data()
    ceiling = load(
        f.ROOT / "rtm-autoresearch-5309-order-bound.json", group.split.CEILING
    )
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert src[-1] == locked["test"]
    study = joint.Study(models, gates, src, predictor=group.split.forecast)
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80
    windows, err = joint.check(study, ref, ceiling)
    error = max(err, audit(locked, windows, study.blocks, models[0].rates.numpy()))
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5328,
        "registration": REG,
        "sources": [
            shift.LOCK,
            group.LOCK,
            joint.bound.LOCK,
            group.split.CEILING,
            shift.pairs.LOCK,
            shift.limit.LOCK,
        ],
        "train": ref["train"],
        "test": src[-1],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "tables": [m.rates.tolist() for m in models],
        "blocks": blocks,
        "windows": joint.bound.WINDOWS,
        "windowMethods": ["early", "prior"],
        "gains": windows,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
