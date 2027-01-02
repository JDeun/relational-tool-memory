"""WAXWING. Learn a device law from unlabelled tools before choosing on a new one."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

DEVICES = tuple(
    tuple(Q(x, 8) for x in d) for d in ((1, 5, 7), (3, 7, 5), (6, 6, 7), (7, 7, 6))
)
FEE = Q(1, 128)
TOOLS = (0, 1, 2, 4)
ACTIONS = ("A", "B", "AA", "AB", "BA", "BB")


def binomial(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def calibration(device):
    # Draw one latent channel per tool, then three independent probes.
    pi, u, v = device
    return tuple(
        pi * binomial(3, k, u) + (1 - pi) * binomial(3, k, 1 - v) for k in range(4)
    )


def posterior(laws, counts):
    weights = [prod((law[k] for k in counts), start=Q(1)) for law in laws]
    total = sum(weights)
    return total / len(laws), tuple(w / total for w in weights)


def mix(rows, weights):
    return tuple(
        sum(x * p for x, p in zip(column, weights, strict=True))
        for column in zip(*rows, strict=True)
    )


def joint(device, k):
    """Two masses by hidden channel after report A, then two after report B."""
    pi, u, v = device
    a = pi * binomial(5, k, u)
    b = (1 - pi) * binomial(5, k, 1 - v)
    return a * u, b * (1 - v), a * (1 - u), b * v


def pick(a, b):
    return "A" if a >= b else "B"


def decision(row, allow=True):
    a, b, c, d = row
    immediate = max(a + c, b + d)
    gain = max(a, b) + max(c, d) - immediate
    if allow and gain > FEE * sum(row):
        return pick(a, b) + pick(c, d)
    return pick(a + c, b + d)


def conflict(row, action):
    """Unnormalized net for a disagreement between the current signals."""
    hit = row[int(action[0] == "B")] + row[2 + int(action[-1] == "B")]
    return hit - (len(action) == 2) * FEE * sum(row)


def direct(row, allow=True):
    # Actions ordered for exact ties: no probe first, then A before B.
    options = ACTIONS if allow else ACTIONS[:2]
    return max(options, key=lambda x: conflict(row, x))


def outcome(row, action):
    # Aggregate all four current signal combinations. Only conflicting
    # signals can trigger a request, charged once for both questions.
    mass = sum(row)
    hit = requests = Q(0)
    for x, y in product((-1, 1), repeat=2):
        if x == y:
            hit += mass / 4
            continue
        if len(action) == 2:
            requests += mass / 4
        for i, value in enumerate(row):
            truth = (x, y)[i % 2]
            chosen = action[0 if i < 2 else -1]
            hit += value * ((x if chosen == "A" else y) == truth) / 4
    net = hit - requests * FEE
    if net != (mass + conflict(row, action)) / 2:
        raise ArithmeticError("inconsistent signal enumeration")
    return hit, requests, net


def average(trials):
    hit, requests, net = mix([a for _, a in trials], [w for w, _ in trials])
    if not 0 <= requests <= Q(1, 2) or not 0 <= hit <= 1 or hit - requests * FEE != net:
        raise ArithmeticError("invalid integrated action value")
    return {"hit": hit, "requests": requests, "cost": FEE * requests, "net": net}


def known(devices, allow):
    trials = []
    for device, k in product(devices, range(6)):
        row = joint(device, k)
        policy = decision(row, allow)
        if policy != direct(row, allow):
            raise ArithmeticError("known-device optimization disagrees")
        trials.append((Q(1, len(devices)), outcome(row, policy)))
    return average(trials)


def scenario(devices, tools):
    laws = [calibration(d) for d in devices]
    shifted = [(1 - pi, u, v) for pi, u, v in devices]
    populations = {"same": devices, "shift": shifted}
    rules = ("full", "full_fixed", "plugin", "plugin_fixed", "majority", "A")
    trials = {s: {name: [] for name in rules} for s in populations}
    # Counts from different tools are exchangeable. Multiplicities retain
    # the total probability of every ordered training sequence.
    histories = Counter(tuple(sorted(h)) for h in product(range(4), repeat=tools))
    weights = []
    witness = None
    different = Q(0)
    for counts, multiplicity in histories.items():
        likelihood, belief = posterior(laws, counts)
        training_mass = likelihood * multiplicity
        weights.append((training_mass, belief))
        plug = mix(devices, belief)
        for k in range(6):
            # Freeze all actions before consulting either evaluation law.
            full = mix([joint(d, k) for d in devices], belief)
            simplified = joint(plug, k)
            actions = {
                "full": decision(full),
                "full_fixed": decision(full, False),
                "plugin": decision(simplified),
                "plugin_fixed": decision(simplified, False),
                "majority": pick(k, 5 - k),
                "A": "A",
            }
            if actions["full"] != direct(full) or actions["full_fixed"] != direct(
                full, False
            ):
                raise ArithmeticError("same-information direct rule differs")
            if actions["full"] != actions["plugin"]:
                different += training_mass * sum(full) / 2
            gap = (
                conflict(full, actions["full"]) - conflict(full, actions["plugin"])
            ) / sum(full)
            if gap > 0 and (witness is None or gap > witness["conditional_loss"]):
                witness = {
                    "train_counts": counts,
                    "train_mass_unordered": training_mass,
                    "posterior": belief,
                    "plugin_device": plug,
                    "new_A_count": k,
                    "event_mass_including_conflict": training_mass * sum(full) / 2,
                    "posterior_A": (full[0] + full[2]) / sum(full),
                    "plugin_A": (simplified[0] + simplified[2]) / sum(simplified),
                    "full": actions["full"],
                    "plugin": actions["plugin"],
                    "conditional_loss": gap,
                }
            for s, truth in populations.items():
                actual = mix([joint(d, k) for d in truth], belief)
                for name, policy in actions.items():
                    trials[s][name].append((training_mass, outcome(actual, policy)))
    if sum(w for w, _ in weights) != 1 or mix(
        [b for _, b in weights], [w for w, _ in weights]
    ) != (Q(1, len(devices)),) * len(devices):
        raise ArithmeticError("training posterior fails marginal check")
    scores = {}
    for s, truth in populations.items():
        values = {name: average(rows) for name, rows in trials[s].items()}
        values["known_fixed"] = known(truth, False)
        values["known"] = known(truth, True)
        ceiling = "full" if s == "same" else "known"
        if any(values[r]["net"] > values[ceiling]["net"] for r in rules):
            raise ArithmeticError("policy exceeds applicable bound")
        if values["known"]["net"] < values["full"]["net"]:
            raise ArithmeticError("known device underperforms")
        scores[s] = values
    return {
        "training_count_patterns": len(histories),
        "scores": scores,
        "action_disagreement_mass": different,
        "largest_conditional_plugin_loss": witness,
    }


def evaluate():
    laws = [calibration(d) for d in DEVICES]
    if len(set(laws)) != len(DEVICES) or any(sum(x) != 1 for x in laws):
        raise ArithmeticError("invalid or indistinguishable calibration laws")
    return {
        "devices": DEVICES,
        "calibration_laws": laws,
        "fee": FEE,
        "scope": "Uniform device prior. All training tools share that device. Shift complements prevalence only on the new tool.",
        "actions": "One letter chooses immediately. Two letters are choices after reports A and B. Fixed means no recheck.",
        "cases": {n: scenario(DEVICES, n) for n in TOOLS},
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), default=str))
