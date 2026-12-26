"""ALKAID. Buy a repeat only when learned post-test actions justify its cost."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_megrez as m
import torch


def bets(book, q, freq):
    # No evaluation law enters the purchase decision.
    if sum(freq[1:3]) != freq[0] or sum(freq[3:5]) != freq[0] or freq[0] <= 0:
        raise ValueError("missing paired observations")
    out = []
    for start in (1, 3):
        extra = Q(0)
        for j in (start, start + 1):
            best = book.evaluate(q[j])[-1]
            frozen = book.evaluate(q[0], q[j])[-1]
            extra += freq[j] * (best - frozen)
        out.append(extra / freq[0])
    return out


def decide(gains, n):
    if not n or 128 * n * max(gains) <= 1:
        return 0
    return 7 if gains[0] >= gains[1] else 8


def positions(i, choice):
    return {0: (i,), 7: (i + 1, i + 2), 8: (i + 3, i + 4)}[choice]


def plan(book, q, freq):
    gain = [bets(book, q[i : i + 5], freq[i : i + 5]) for i in range(0, 40, 5)]
    return {n: [decide(x, n) for x in gain] for n in (0, *a.USES)}


def price(book, law, q, actions, n):
    mass = cause = hit = value = seven = eight = 0
    for w, choice in enumerate(actions):
        for i in positions(5 * w, choice):
            u, d = law[i]
            row = book.raw(q[i])
            cause += u if 2 * q[i] >= 1 else d
            hit += u * row[0] + d * row[4]
            value += u * row[3] + d * row[7]
            mass += u + d
            seven += (u + d) * (choice == 7)
            eight += (u + d) * (choice == 8)
    if mass != sum(map(sum, law[::5])) or not n and seven + eight:
        raise ArithmeticError("selection")
    rate = Q(seven + eight, mass)
    fee = rate / (128 * n) if n else Q(0)
    scale = 128 * book.mass * mass
    return {
        "F": Q(hit, scale),
        "cause": Q(cause, mass),
        "net": Q(value, scale) - fee,
        "probe": rate,
        "prob7": Q(seven, mass),
        "prob8": Q(eight, mass),
        "cost_mu": 10**6 * fee,
    }


def run(book, laws, models):
    output = []
    for model in models:
        scores = {}
        for key, columns in predictions(model).items():
            record = {}
            for col, h in enumerate(a.HORIZONS):
                q = [Q(row[col]) for row in columns]
                decisions = plan(book, q, model["counts"])
                panel = {}
                for name, world in laws.items():
                    rows = {}
                    for n, actions in decisions.items():
                        entry = price(book, world[h], q, actions, n)
                        if n:
                            entry["gain_mu"] = (
                                entry["net"] - rows["none"]["net"]
                            ) * 10**6
                        rows[str(n) if n else "none"] = entry
                    panel[name] = rows
                record[h] = {"actions": decisions, "panel": panel}
            scores[key] = record
        output.append(
            {
                "seed": model["seed"],
                "scores": scores,
                "matches_exact": scores["matrix"] == scores["exact"],
            }
        )
    return output


@torch.no_grad()
def predictions(model):
    x = m.features(torch.arange(40))
    ctx = m.u.context(model["seed"], x)
    w = {k: torch.tensor(v, dtype=m.u.DT) for k, v in model["weights"].items()}
    return {
        "table": model["table"],
        **{
            k: m.predict(ctx, x, w.get(k, w["matrix"]), k).tolist()
            for k in (*m.DIMS, "exact", "literal", "remove", "reverse", "drop", "flip")
        },
    }


if __name__ == "__main__":
    m.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            run(a.z.compile_book(), a.laws(), models),
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
