"""R5299. Cross the source of delayed priors with current cause judgments."""

import json

import numpy as np
import rtm_carry_online_budget_repair_attribution as prev
import torch

REG = "67bf7bcfb0daa599faded9897a16c64059e1afe5"
LOCK = "9596943b55904b281d4ca50ad3f2c95e21ab74806209e872d53bbbb7e3fa4338"
old = prev.old
NAMES = ("I/I", "I/D", "D/I", "D/D", "I/common", "D/common")


def components(v):
    ii, id_, di, dd, ic, dc = v
    current = ((ii - di) + (id_ - dd)) / 2
    past = ((ii - id_) + (di - dd)) / 2
    return np.stack((ii - dd, current, past, ic - dc))


def crossed(w, data, sample, schedule, rules):
    idx, route, u, side = sample
    rates = np.repeat(schedule, 8)
    received = np.where(u < np.repeat(rates, 16), side, 0)
    result = np.zeros((6, 16, 3))
    for seed in range(5):
        a, b, c = [
            (prev.previous.model(i, n), seed) for i, n in [(0, "I"), (0, "D"), (1, "D")]
        ]
        bars = {}
        for name in [a, b, c]:
            observed = data[name][idx, route, received]
            bars[name] = prev.thresholds(observed, (*rules[name][:3], np.arange(161)))
        for i, (current, past) in enumerate(
            [(a, a), (a, b), (b, a), (b, b), (a, c), (b, c)]
        ):
            for h, r in enumerate(rates):
                sl = slice(32 * h, 32 * h + 32)
                x = rules[current][3][bars[past][:, h]]
                y = rules[c][3][bars[c][:, h]]
                result[i, h] += (
                    prev.integrate(w[sl], r, data[current][sl], data[c][sl], x, y) / 5
                )
    return result


def summary(blocks):
    rows = {}
    for s, group in blocks.items():
        rows[s] = {}
        for env in ("usual", "shifted"):
            both = [v for k, v in group.items() if k.startswith(env + "/")]
            assert len(both) == 2
            diff = components(np.mean(both, axis=0))
            rows[s][env] = {
                name: diff[:, sl].mean(1).tolist() for name, sl in prev.WINDOWS.items()
            }
    rare = blocks["rare"]
    wins = [k for k, v in rare.items() if components(v)[3, :, 0].mean() > 1e-12]
    deleted = {}
    for e in ("usual", "shifted"):
        v = np.mean(
            [components(x)[3, :, 0] for k, x in rare.items() if k.startswith(e + "/")],
            axis=0,
        )
        deleted[e] = ((v.sum() - v) / (len(v) - 1)).tolist()
    return {
        "summary": rows,
        "wins": wins,
        "excluded": deleted,
        "pass": len(wins) == 4 and all(min(x) > 1e-12 for x in deleted.values()),
    }


@torch.no_grad()
def report():
    p = old.ctx.ROOT / "rtm-autoresearch-5298-repair-attribution.json"
    assert old.transfer.pred.sha(p) == LOCK
    ref = json.loads(p.read_text())
    _, test, rules = prev.previous.prepare()
    out = {s: {} for s in old.SCENARIOS}
    error = 0.0
    for k, (w, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if k.startswith("usual/") else 1])
        for s, schedule in old.SCENARIOS.items():
            v = crossed(w, data, sample, schedule, rules)
            total, now, before, _ = components(v)
            error = max(
                error,
                float(abs(v[[0, 3]] - ref["blocks"][s][k][0]).max()),
                float(abs(total - now - before).max()),
            )
            out[s][k] = v
    assert error < 1e-12
    return {
        "run": 5299,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "axes": NAMES,
        "metrics": prev.previous.FIELDS[:3],
        "components": ["total", "current", "past", "common"],
        "draws": old.TRIALS,
        "seeds": old.SEEDS,
        "error": error,
        **summary(out),
        "blocks": {
            s: {k: v.tolist() for k, v in group.items()} for s, group in out.items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
