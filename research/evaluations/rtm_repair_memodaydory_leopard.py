"""LEOPARD. Separate errors due to sign projection, storage and output recovery."""

import json
import sys
from fractions import Fraction
from math import prod
from pathlib import Path

import rtm_repair_memodaydory_jaguar as j

SEEDS = tuple(str(s) for s in range(1805201, 1805205))
STARTS = tuple(range(13, 17))
SOURCES = ("local", "skip")
MODES = ("soft", "uniform", "reverse")
PATHS = ("slot", "sum", "hidden", "fp64", "bf16")
METHODS = ("base", "direct") + tuple(
    f"{source}_{mode}_{path}" for source in SOURCES for mode in MODES for path in PATHS
)


def weight(state, obs):
    """The TIGER likelihood has denominator 16**4 for every device."""
    a, b, s = state
    signal = (6 * a - s, 5 * b + 2 * s, 5 * a * b - 2 * s, 7 * s)
    return prod(8 + v * y for v, y in zip(signal, obs, strict=True))


def law():
    if len(STARTS) * len(j.PAYLOADS) != j.BLOCK:
        raise ValueError("incompatible neutral context count")
    for h, state in enumerate(j.STATES):
        loc = j.LOCATIONS.index(state[:2])
        truth = "".join(str(int(p[loc] > 0)) * len(STARTS) for p in j.PAYLOADS)
        weights = [weight(state, o) for o in j.OBSERVATIONS]
        if sum(weights) != j.LAW_DENOM:
            raise ArithmeticError("likelihood normalization failed")
        for i, w in enumerate(weights):
            yield h, i, w, truth


def oracle():
    return j.codes(
        [
            [sum(weight((a, b, s), o) for s in (-1, 1)) for a, b in j.LOCATIONS]
            for o in j.OBSERVATIONS
        ]
    )


def frozen(nets, expected):
    rules = {k: {} for k in METHODS}
    for seed in SEEDS:
        for name in METHODS:
            seq = nets[seed][name]["codes"]
            if (
                not isinstance(seq, str)
                or len(seq) != j.ROWS
                or not set(seq) <= set("01")
            ):
                raise ValueError(f"invalid sign vector for {seed} {name}")
            if name == "direct" and seq != expected:
                raise ArithmeticError(f"direct sign disagreement for {seed}")
            rules[name][seed] = seq
    return rules


def contrasts():
    for source in SOURCES:
        p = source + "_soft_"
        yield p + "slot", ("direct", p + "sum")
        yield p + "fp64", (p + "slot", p + "hidden", p + "sum", "direct")
        yield p + "bf16", (p + "fp64", p + "sum")
        yield (
            p + "hidden",
            ("base", source + "_uniform_hidden", source + "_reverse_hidden"),
        )
    for path in PATHS:
        yield "skip_soft_" + path, ("local_soft_" + path,)


def compare(rules, cases, metrics):
    out = {}
    for left, others in contrasts():
        for right in others:
            row = j.paired(rules[left], rules[right], cases)
            delta = Fraction(metrics[left]["accuracy"]) - Fraction(
                metrics[right]["accuracy"]
            )
            if Fraction(row["mean"]) != delta:
                raise ArithmeticError("paired and marginal scores disagree")
            out.setdefault(left, {})[right] = row
    return out


def evaluate(tiger, lion):
    rules = frozen(lion["nets"], j.direct(tiger["counts"]))
    rules["oracle"] = dict.fromkeys(SEEDS, oracle())
    cases = tuple(law())
    metrics = {k: j.tally(v, cases) for k, v in rules.items()}
    bound = Fraction(metrics["oracle"]["accuracy"])
    if any(
        Fraction(x) > bound for row in metrics.values() for x in row["seeds"].values()
    ):
        raise ArithmeticError("exceeded Bayes bound")
    pairs = compare(rules, cases, metrics)
    slot = pairs["skip_soft_slot"]["direct"]
    return {
        "states": j.STATES,
        "observations": j.OBSERVATIONS,
        "starts": STARTS,
        "rows_per_seed": j.ROWS,
        "methods": metrics,
        "comparisons": pairs,
        "skip_slot_within_1pp": abs(Fraction(slot["mean"])) <= Fraction(1, 100),
        "skip_slot_drop_within_1pp": all(
            abs(Fraction(x)) <= Fraction(1, 100) for x in slot["drop"]
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
