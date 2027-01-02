"""R1649. Separate a missing direction from insufficient signal strength."""

import json

import numpy as np
import rtm_trust_repeated_limit as trial
import torch

blocks, score, b = trial.blocks, trial.score, trial.b


def solve(parts, old, y):
    values = np.zeros((3, 128, 2, 2, 3))
    first = old["firstDifference"]["active"]
    for j, cut in enumerate(blocks.CUTS):
        for mode in (0, 1):
            curves = [score.curve(row[j], bool(mode)) for row in parts]
            for i, t in enumerate(first):
                n = 2 if t >= cut else 1
                for start in range(i * 2, i * 2 + 2, n):
                    group = slice(start, start + n)
                    for h, z in enumerate((-1.6, 1.6)):
                        values[j, group, h, mode] = trial.envelope(
                            curves[group], y[group, cut : cut + 16], z
                        )
    return values


def select(values, signs):
    assert signs.shape == values.shape[:2]
    return np.where(
        (signs == 0)[..., None, None],
        0.0,
        np.where((signs > 0)[..., None, None], values[:, :, 1], values[:, :, 0]),
    )


def draws():
    rng = np.random.default_rng(164901)
    # R1215 indexes a pair by (block * 4 + family) * 8 + position.
    counts = rng.multinomial(16, np.full(16, 1 / 16), size=(20000, 4))
    ordered = counts.reshape(-1, 4, 2, 8).transpose(0, 2, 1, 3)
    assert (ordered.sum((1, 3)) == 16).all()
    return ordered.reshape(-1, 64)


def contrast(a, c, w):
    diff = a[..., 0].max(2) - c[..., 0].max(2)
    d = diff.sum(0).reshape(64, 2).mean(1)
    return {
        "mean": float(d.mean()),
        "byCut": diff.mean(1).tolist(),
        "bounds": np.quantile(w @ d / 64, [0.025, 0.975]).tolist(),
    }


def report():
    parts, old, signals, _ = trial.data()
    _, y, _ = score.plan.age.controls()["pairs"]
    values = solve(parts, old, y.reshape(128, 64))
    best = trial.summarize([values[:, :, 0], values[:, :, 1]])
    previous = json.loads(
        (score.root / "rtm-autoresearch-1232-direct.json").read_bytes()
    )
    for k in trial.MODES:
        prior = previous["envelope"][k]["0.1"]
        assert (
            prior["upper"] + 1e-11 >= best[k]["grid"]
            and prior["grid"] <= best[k]["upper"] + 1e-11
        )
        assert abs(prior["upper"] - best[k]["upper"]) < 2.4e-7
    weights = draws()
    rows = {}
    readings = {}
    for m, v in signals.items():
        s = np.stack(
            [
                np.asarray(v)[
                    :, blocks.surf.baseline.trial.data.ORDER.index(("active", cut))
                ]
                for cut in blocks.CUTS
            ]
        )
        for j, cut in enumerate(blocks.CUTS):
            same = np.array(old["firstDifference"]["active"]) >= cut
            np.testing.assert_array_equal(s[j, ::2][same], s[j, 1::2][same])
        a = select(values, np.sign(s))
        c = select(values, -np.sign(s))
        readings[m] = a
        rows[m] = {
            "keep": trial.summarize([a]),
            "reverse": trial.summarize([c]),
            "difference": contrast(a, c, weights),
            "zero": int((s == 0).sum()),
            "over": int((abs(s) > 0.1).sum()),
        }
    pools = {
        name: trial.summarize(
            [a for k, a in readings.items() if (k in trial.LOCKS) == is_lm]
        )
        for name, is_lm in (("allInternal", True), ("allDirect", False))
    }
    return {
        "run": 1649,
        "source": score.LOCK,
        "pairs": 64,
        "newTargets": 0,
        "parents": trial.LOCKS,
        "span": trial.SPAN,
        "free": best,
        "positive": trial.summarize([values[:, :, 1]]),
        "negative": trial.summarize([values[:, :, 0]]),
        "rows": rows,
        "pools": pools,
        "expected": rows["olmo-1b"]["keep"]["either"]["upper"]
        < 0.0005
        <= best["either"]["grid"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
