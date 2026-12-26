"""SANDERLING. Contrast the same fitted question under exchanged channel weights."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_dunlin as d
import torch

k = d.k
SEEDS = tuple(range(1842101, 1842125))


def contrast(raw, exchanged):
    if raw.shape != exchanged.shape or raw.shape[-1] != 4:
        raise ValueError("need both orders of four signal combinations")
    out = raw.clone()
    out[..., k.CONFLICT] -= exchanged[..., k.CONFLICT]
    return out


def signed_gap(scores, channel):
    return (scores[..., k.CONFLICT] * channel[..., k.CONFLICT]).flatten()


def summarize(cases):
    rows = {}
    for key in cases[0]["mistakes"]:
        counts = [item["mistakes"][key] for item in cases]
        rows[key] = {"different": sum(counts), "affected": sum(a != 0 for a in counts)}
    rates = {}
    for rate in map(str, d.RATES):
        means = {}
        for name in cases[0]["rates"][rate]:
            means[name] = {
                q: sum(Q(a["rates"][rate][name][q]) for a in cases) / len(cases)
                for q in d.SIZES
            }
        rates[rate] = means
    better = rows["contrast"]["different"] < rows["selected"]["different"]
    for table in rates.values():
        better &= all(
            table["contrast"][q] > table["selected"][q] for q in ("pooled", "both")
        )
    return {
        "mistakes": rows,
        "mean": rates,
        "min_signed_gap": min(a["gap"] for a in cases),
        "improved": better,
        "beats_every_control": all(
            table["contrast"]["pooled"] > table[c]["pooled"]
            for table in rates.values()
            for c in ("expanded", "channel", "output")
        ),
    }


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    train = k.probes(torch.Generator().manual_seed(seed + 100), k.N)
    model = k.train(stack, *train)
    w = d.support()
    normal = k.selected(stack, model, w)
    swap = k.selected(stack, model, w.flip(1))
    direct = k.selected(stack, model, w, True)
    other = k.selected(stack, model, w.flip(1), True)
    score = contrast(normal.scores, swap.scores)
    expanded = contrast(direct.scores, other.scores)
    err = float((score - expanded).abs().max())
    if not err <= k.TOL:
        raise ArithmeticError("expanded contrast differs")
    # No training or route choice below. Attach the controls only now.
    pred, _ = k.predict(stack, model, normal)
    preds = {"contrast": k.u.labels(score), "expanded": k.u.labels(expanded)}
    for key in ("base", "selected", "channel", "output", "exact"):
        preds[key] = pred[key]
    majority = preds["channel"]
    gap = signed_gap(score, majority)
    errors = {key: int((value != majority).sum()) for key, value in preds.items()}
    disagree = preds["contrast"] != preds["expanded"]
    expected = {}
    for rate in d.RATES:
        expected[str(rate)] = {
            name: m["accuracy"] for name, m in d.expectations(preds, rate).items()
        }
    return {
        "seed": seed,
        "route": model.route,
        "mistakes": errors,
        "different_from_expansion": int(disagree.sum()),
        "max_abs": err,
        "gap": float(gap.min()),
        "moved": d.differences(preds["contrast"], preds["selected"])["cells"],
        "minority": d.differences(preds["contrast"], majority)["cells"],
        "rates": expected,
    }


def evaluate():
    cases = [audit(n) for n in SEEDS]
    return {
        "cases": cases,
        "summary": summarize(cases),
        "conflict_reads_per_method": {"selected": 1, "contrast": 2, "expanded": 2},
        "scope": "Agreement uses original predictions. Mistakes count disagreements with the channel rule, not sampled labels.",
    }


if __name__ == "__main__":
    k.t.setup()
    print(json.dumps(evaluate(), sort_keys=True, default=str, allow_nan=False))
