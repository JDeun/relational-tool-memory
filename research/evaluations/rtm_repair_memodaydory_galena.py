"""GALENA. Separate the learned information tree from its actual evaluation."""

import json
import sys
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

import rtm_repair_memodaydory_jade as j
import rtm_repair_memodaydory_mica as m
import rtm_repair_memodaydory_zircon as z
import torch

CHANNELS = {"main": (Q(1, 4), Q(0), Q(1, 32)), "extra": (Q(1, 16), Q(1, 4), Q(1, 8))}


def forecast(v, freq, p):
    out = [(p, 1 - p)]
    for i in (1, 3):
        if freq[i] + freq[i + 1] != freq[0] or not freq[0]:
            raise ValueError("missing paired probes")
        r = Q(freq[i + 1], freq[0])
        y0, y1 = z.project(p, r, v[i + 1] - v[i])
        out.extend([((1 - r) * y0, (1 - r) * (1 - y0)), (r * y1, r * (1 - y1))])
        if out[i][0] + out[i + 1][0] != p:
            raise ArithmeticError("incoherent")
    return out


def estimate(values, counts):
    laws = [[], []]
    for word in range(8):
        i = 5 * word
        p = (Q(values[i]) + Q(values[40 + i])) / 2
        cases = []
        for k in range(2):
            start = 40 * k + i
            cases.append(
                forecast(
                    list(map(Q, values[start : start + 5])), counts[k][i : i + 5], p
                )
            )
        # Only compare within a word. Use a common exact unit for its two devices.
        unit = lcm(*(q.denominator for table in cases for pair in table for q in pair))
        for k, table in enumerate(cases):
            laws[k].extend((int(x * unit), int(y * unit)) for x, y in table)
    return laws


@torch.no_grad()
def predictions(model):
    ctx = j.q.context(model["seed"], 80)
    x = j.features(torch.arange(80))
    t = {k: torch.tensor(v, dtype=j.u.DT) for k, v in model["weights"].items()}
    out = {k: j.r.predict((ctx.net, ctx.mem), x, t[k], k) for k in j.r.DIMS}
    for k in ("fixed", "gated"):
        for mode in ("matrix", "exact", "remove", "reverse", "drop"):
            name = k if mode == "matrix" else k + "_" + mode
            out[name] = j.distributed(ctx, x, t[k], k, mode).prediction
    return out


def evaluate(book, truth, model):
    scores = {}
    for key, values in predictions(model).items():
        results = {}
        for col, (h, n) in enumerate(m.USES.items()):
            learned = estimate(values[:, col].tolist(), model["counts"])
            target = [truth[name][h] for name in ("fresh", "original")]
            results[h] = {
                channel: m.panel(book, learned, target, n, *args)
                for channel, args in CHANNELS.items()
            }
        scores[key] = results
    return {
        "seed": model["seed"],
        "scores": scores,
        "matches": {k: scores[k] == scores[k + "_exact"] for k in ("fixed", "gated")},
    }


def study(path):
    models = json.loads(Path(path).read_text())
    if tuple(x["seed"] for x in models) != j.q.SEEDS:
        raise ValueError("unexpected training run")
    book = m.z.compile_book()
    truth = m.a.laws()
    return [evaluate(book, truth, model) for model in models]


if __name__ == "__main__":
    j.u.setup()
    print(
        json.dumps(study(sys.argv[1]), sort_keys=True, default=float, allow_nan=False)
    )
