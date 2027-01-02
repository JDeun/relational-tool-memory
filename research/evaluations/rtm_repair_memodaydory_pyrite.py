"""PYRITE. Compare a learned target change with physical and capped writes."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_flint as f
import rtm_repair_memodaydory_galena as a
import torch


def cap_ratio(seed, limit):
    zero = f.vectors(seed, 0)
    two = f.vectors(seed, 2)
    return (limit * zero.norm(dim=1) / two.norm(dim=1)).clamp(max=1)


@torch.no_grad()
def predictions(model):
    seed = model["seed"]
    ctx = f.j.q.context(seed, 80)
    x = f.j.features(torch.arange(80))
    w = {k: torch.tensor(z, dtype=f.u.DT) for k, z in model["weights"].items()}
    t = w["pulse"]
    ratios = cap_ratio(seed, 2)
    out = {key: f.r.predict((ctx.net, ctx.mem), x, w[key], key) for key in f.r.DIMS}
    out["direct"] = f.direct(ctx, x, t)
    out["direct_cap"] = f.direct(ctx, x, t, ratios)
    errors = {}
    for name, data, count, cap in (
        ("bare", x, 0, None),
        ("protected", x, 2, None),
        ("cap", x, 2, 2),
        ("remove", 0 * x, 2, None),
        ("reverse", -x, 2, None),
    ):
        state = f.write(ctx, data, t, seed, count, cap)
        h = f.j.q.literal(ctx.net, ctx.mem.previous, ctx.mem.slot, state)
        y = f.j.head(h, t)
        reduced = f.j.head(f.j.q.reduced(ctx.net, ctx.mem, state), t)
        exact = f.direct(ctx, data, t, ratios if cap else None)
        errors[name] = {
            "reduced": float((y - reduced).abs().max()),
            "direct": float((y - exact).abs().max()),
            "cause": int(((y >= 0.5) != (exact >= 0.5)).sum()),
            "max_change": float((state - ctx.mem.previous.state).abs().max()),
        }
        out[name] = y
    return out, errors, ratios.tolist()


def evaluate(book, worlds, model):
    values, errors, ratios = predictions(model)
    scores = {}
    for key, y in values.items():
        data = {}
        for col, (h, n) in enumerate(a.m.USES.items()):
            learned = a.estimate(y[:, col].tolist(), model["counts"])
            true = [worlds[d][h] for d in ("fresh", "original")]
            data[h] = {
                label: a.m.evaluate(book, learned, true, n, *args)
                for label, args in a.CHANNELS.items()
            }
        scores[key] = data
    return {
        "seed": model["seed"],
        "scores": scores,
        "errors": errors,
        "retained": ratios,
        "match": scores["direct"] == scores["protected"] == scores["bare"],
        "match_cap": scores["direct_cap"] == scores["cap"],
    }


if __name__ == "__main__":
    f.u.setup()
    book = a.m.z.compile_book()
    worlds = a.m.a.laws()
    models = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [evaluate(book, worlds, model) for model in models],
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
