"""SAILFISH. Exact Bayes decisions after erasing order, time, or device identity.

The two H0 reports have independent errors conditional on one fixed latent
state. Their joint likelihood is invariant to exchanging their positions.
For known command counts, signed differences reconstruct the numbers of
matches. A coarser decoder must pool joint masses over all compatible raw
histories before maximizing, not average their conditional accuracies.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

SIGNS = (1, -1)
LATENT = tuple(product(SIGNS, repeat=4))
COMMANDS = ("H0", "H0", "H1", "N0", "N1", "R1")
GOALS = ("current", "change_sign")
METHODS = ("command", "merge_time", "merge_devices", "discard_past", "sum")
TRANSITIONS = (0, 1, 4, 8, 12, 16)
DEVICE = (1, 4, 7)
DENOM = 2 * 16**3 * 8**6


def features(word):
    a, b, c, d, e, f = word
    return {
        "command": (a + b, c, d, e, 0, f),
        "merge_time": (a + b + d, c + e, 0, f),
        "merge_devices": (a + b + c, d + e, 0, f),
        "discard_past": (d, e, 0, f),
        "sum": (a + b + c + d + e + f,),
    }


def signs(state):
    old, flip, d0, d1 = state
    now = old * flip
    return (old * d0, old * d0, old * d1, now * d0, now * d1, d1)


def likelihood(word, state):
    return 7 ** sum(a == b for a, b in zip(word, signs(state), strict=True))


def compressed(counts, state):
    old, flip, d0, d1 = state
    row = (old * d0, old * d1, old * flip * d0, old * flip * d1, d0, d1)
    correlation = sum(x * y for x, y in zip(counts, row, strict=True))
    return 7 ** ((6 + correlation) // 2)


def prior(state, params):
    _, flip, d0, d1 = state
    w = 1
    for rate, sign in zip(params, (flip, d0, d1), strict=True):
        w *= rate if sign < 0 else 16 - rate
    return w


def response_bank():
    bank = {}
    for word in product(SIGNS, repeat=6):
        key = features(word)["command"]
        row = tuple(likelihood(word, h) for h in LATENT)
        if row != tuple(compressed(key, h) for h in LATENT):
            raise ArithmeticError("command likelihood")
        bank[word] = row
    for word, row in bank.items():
        if bank[(word[1], word[0], *word[2:])] != row:
            raise ArithmeticError("H0 exchange")
    if any(sum(column) != 8**6 for column in zip(*bank.values(), strict=True)):
        raise ArithmeticError("noise normalization")
    return bank


def joints(params, bank):
    weights = tuple(prior(h, params) for h in LATENT)
    if sum(weights) != 2 * 16**3:
        raise ArithmeticError("prior normalization")
    out = {goal: {} for goal in GOALS}
    for word, channel in bank.items():
        joint = [w * l for w, l in zip(weights, channel, strict=True)]
        mass = sum(joint)
        current = sum(
            w for w, (old, flip, _, _) in zip(joint, LATENT, strict=True) if old == flip
        )
        unchanged = sum(
            w for w, (_, flip, _, _) in zip(joint, LATENT, strict=True) if flip > 0
        )
        out["current"][word] = (current, mass - current)
        out["change_sign"][word] = (unchanged, mass - unchanged)
    for law in out.values():
        if sum(map(sum, law.values())) != DENOM:
            raise ArithmeticError("joint mass")
        for word, values in law.items():
            if values != law[(word[1], word[0], *word[2:])]:
                raise ArithmeticError("swapped predictions")
    return out


def decide(weights):
    return 1 if weights[0] >= weights[1] else -1


def groups_for(words):
    groups = {k: defaultdict(list) for k in METHODS}
    for word in words:
        for k, summary in features(word).items():
            groups[k][summary].append(word)
    return groups


def pooled(law, groups):
    """Sign order is positive, negative. Histories have unequal mass."""
    hits = ties = changed = forced = 0
    witness = None
    for summary, words in groups.items():
        mass = tuple(map(sum, zip(*(law[w] for w in words), strict=True)))
        pick = decide(mass)
        hits += max(mass)
        if mass[0] == mass[1]:
            ties += sum(mass)
        strict = {}
        for word in words:
            a, b = law[word]
            if pick != decide((a, b)):
                changed += a + b
            if a != b:
                strict.setdefault(decide((a, b)), word)
        if len(strict) == 2:
            forced += 1
            if witness is None:
                witness = {
                    "summary": summary,
                    "pooled_decision": pick,
                    "words": [strict[s] for s in SIGNS],
                    "full_positive_probabilities": [
                        Q(law[strict[s]][0], sum(law[strict[s]])) for s in SIGNS
                    ],
                }
    return hits, ties, changed, forced, witness


def evaluate(law, groups):
    raw = sum(max(values) for values in law.values())
    rows = {}
    examples = {}
    for name, buckets in groups.items():
        hits, ties, changed, forced, witness = pooled(law, buckets)
        if hits > raw or (hits < raw) != (forced > 0):
            raise ArithmeticError("loss versus strict opposing signs")
        if name == "command" and (hits != raw or changed):
            raise ArithmeticError("exchangeable observations lost information")
        rows[name] = {
            "hits": Q(hits, DENOM),
            "loss": Q(raw - hits, DENOM),
            "tie_mass": Q(ties, DENOM),
            "decision_change_mass": Q(changed, DENOM),
            "strict_conflict_classes": forced,
        }
        if witness is not None:
            examples[name] = witness
    return rows, examples


def study():
    bank = response_bank()
    groups = groups_for(bank)
    cases = []
    maxima = {goal: {} for goal in GOALS}
    for params in product(TRANSITIONS, DEVICE, DEVICE):
        point = tuple(Q(v, 16) for v in params)
        row = {"parameters": point}
        for goal, law in joints(params, bank).items():
            scores, examples = evaluate(law, groups)
            row[goal] = scores
            for method, score in scores.items():
                loss = score["loss"]
                record = maxima[goal].setdefault(
                    method,
                    {
                        "loss": Q(-1),
                        "positive_loss_settings": 0,
                    },
                )
                record["positive_loss_settings"] += int(loss > 0)
                if loss > record["loss"]:
                    record.update(
                        loss=loss, settings=[point], witness=examples.get(method)
                    )
                elif loss == record["loss"]:
                    record["settings"].append(point)
        cases.append(row)
    return {
        "parameter_order": ["transition", "D0_negative", "D1_negative"],
        "observation_order": COMMANDS,
        "command_summary_order": ["H0", "H1", "N0", "N1", "R0", "R1"],
        "cases": cases,
        "maxima": maxima,
        "settings": len(cases),
        "words_per_setting": len(bank),
        "latent_states": len(LATENT),
        "summary_classes": {m: len(v) for m, v in groups.items()},
        "exchange_identical_per_goal": len(cases) * len(bank),
        "proof": __doc__,
        "scope": "Targets are L1 and F=L0*L1, with F=+1 for no switch. Positive wins ties. Each method knows the true parameters. Loss is relative to raw ordered reports. Witness pairs use the first maximum-loss setting and have strictly opposite full-information majorities. Reference R0 is never purchased.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
