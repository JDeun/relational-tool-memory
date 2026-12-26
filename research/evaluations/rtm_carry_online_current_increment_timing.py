"""R3093–3098. Attribute losses by timing and verified delivery, without refitting."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_variance as variance
import torch

trial = variance.trial
frozen = trial.frozen
NAMES = (*frozen.CANDIDATES, "noExtra")
PARTS = ("before", "earlyCorrect", "earlyWrong", "lateCorrect", "lateWrong")


def partition(steps, stop, flips, chosen):
    h = np.arange(len(steps))[:, None]
    t = np.arange(64)
    start = steps[h, stop] + 2
    arrived = t >= start[..., None]
    obs = (steps[:, :, None] == t).any(1)[:, None]
    late = (obs & arrived).cumsum(-1) > 0
    wrong = ((flips >> chosen) & 1).astype(bool)[..., None]
    early = arrived & ~late
    parts = np.stack(
        (~arrived, early & ~wrong, early & wrong, late & ~wrong, late & wrong)
    )
    assert (parts.sum(0) == 1).all()
    return parts


def component(delta, parts, mask):
    assert mask.any()
    w = trial.W[None, :, None] * mask[:, None, :] / mask.sum()

    def avg(a):
        return (a * w).sum(axis=(-3, -2, -1))

    values = avg(delta * parts)
    assert values[0] == 0
    hold = avg(np.where(parts[1], 0, delta))
    total = avg(delta)
    assert abs(values.sum() - total) < 1e-13 and abs(total - values[1] - hold) < 1e-13
    return {
        "contribution": dict(zip(PARTS, values.tolist(), strict=True)),
        "total": float(total),
        "hold": float(hold),
        "late": float(values[3:].sum()),
        "early": float(values[1:3].sum()),
    }


def report(lock):
    assert trial.seal.sha(variance.audit.RESULT) == lock
    data = json.loads(variance.audit.RESULT.read_text())
    items, key, doc = trial.seal.load()
    assert key == data["seal"]
    y, phase = [
        np.concatenate(a)
        for a in zip(
            *(
                trial.decode(
                    item,
                    trial.panel.b.fresh.read(trial.seal.target(item["version"])),
                    key,
                )
                for item in items
            ),
            strict=True,
        )
    ]
    for item in items:
        v = item["version"]
        assert trial.seal.sha(trial.seal.target(v)) == data["sources"][str(v)]["sha256"]
    matched = np.array([item["matched"] for item in items], bool).reshape(256, 1)
    novel = np.array([item["data"]["novel"] for item in items], bool).reshape(256, 1)
    masks = {
        "all": np.ones_like(y, bool),
        "change": phase == 1,
        "fault": phase == 2,
        "matchedReturn": (phase == 3) & matched,
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel, y.shape),
    }
    rows = {}
    errors = []
    with np.load(frozen.data.PATH) as inputs:
        for t, schedule in enumerate(frozen.SCHEDULES):
            parts = partition(
                inputs["steps"], doc["stop"][t], inputs["flips"], doc["choices"][t]
            )
            risk = dict(
                zip(trial.NAMES, (doc["forecast"][t] - y[:, None, :]) ** 2, strict=True)
            )
            for i, env in enumerate(("usual", "shifted")):
                s = slice(i * 128, (i + 1) * 128)
                prior = data["rows"][env][schedule]
                for scope, mask in masks.items():
                    results = {}
                    for name in NAMES:
                        row = component(
                            (risk["none"] - risk[name])[s], parts[:, s], mask[s]
                        )
                        results[name] = row
                        if scope == "all":
                            expected = prior["brier"]["none"] - prior["brier"][name]
                        elif name in frozen.CANDIDATES:
                            expected = prior["candidates"][name]["protect"][scope][
                                "mean"
                            ]
                        else:
                            continue
                        errors.append(abs(expected - row["total"]))
                    assert len({row["late"] for row in results.values()}) == 1
                    rows[f"{env}/{schedule}/{scope}"] = results
    assert max(errors) < 1e-12 and len(errors) == 100
    return {"run": 3098, "source": lock, "rows": rows, "maxError": max(errors)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
