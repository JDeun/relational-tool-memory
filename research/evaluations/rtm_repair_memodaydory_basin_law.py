"""Plan and read an intervention from observable history and a regime mixture."""

from fractions import Fraction

from rtm_repair_memodaydory_basin_prior import counts, weights
from rtm_repair_memodaydory_tri_counts import joint, posterior


def effects(pair, u):
    if len(pair) != 2 or any(
        z[:2] != [u, s] or type(z[2]) is not int or z[2] not in (0, 1)
        for s, z in enumerate(pair)
    ):
        raise ValueError("Malformed effect")
    return pair[0][2] ^ pair[1][2]


def context(row):
    n, x = row["n"], row["x"]
    if len(row["old"]) != n + 1 or row["anchor"][:2] != [x, 0]:
        raise ValueError("Incomplete basis")
    p = effects(row["old"][0], 0)
    h = sum((p ^ effects(z, 1 << i)) << i for i, z in enumerate(row["old"][1:]))
    r = row["initial"][0][0]
    return n, h, p, r, x


def profile(row, w, *, calc=joint):
    f = effects(row["initial"], row["initial"][0][0])
    args = context(row)
    risk = [posterior(calc(*args, u, w), f)[1] for u in row["options"]]
    return min(range(3), key=risk.__getitem__), risk


def readout(row, w, action, pair=None, revision="live", *, calc=joint):
    if revision not in ("live", "edited", "withdrawn", "restored"):
        raise ValueError("Unknown revision")
    u = row["options"][int(action)]
    args = context(row)
    f = effects(row["initial"], args[3])
    t = calc(*args, u, w)
    if pair is None:
        if revision != "live":
            raise ValueError("No record to edit")
        prob = posterior(t, f)[0]
    else:
        effects(pair, u)
        ledger = {s: y for _, s, y in pair}
        if revision != "live":
            ledger[1] ^= 1
        if revision in ("withdrawn", "restored"):
            del ledger[1]
        if revision == "restored":
            ledger[1] = pair[1][2]
        if len(ledger) == 1:
            prob = posterior(t, f)[0]
        else:
            i = 4 * f + (ledger[0] ^ ledger[1])
            prob = t[i + 2] / (t[i] + t[i + 2])
    return 1 - prob if row["anchor"][2] else prob


def baselines(row):
    return {
        "counts": tuple(v + 1 for v in counts(row)),
        "uniform": (1, 1, 1, 1),
        "hierarchy": weights(row, 5),
    }


def audit(history, probes, choices, predictions, targets):
    """Independent enumeration of the public policies, including mixed actions."""
    from rtm_repair_memodaydory_tri_oracle import oracle

    report = {}
    for seed, selection in choices.items():
        risk = {k: Fraction(0) for k in selection}
        brier = {
            k: Fraction(0)
            for k in ("uniform", "counts", "hierarchy", "hierarchyAtInternal")
        }
        for j, row in enumerate(history):
            w = baselines(row)
            if set(probes[j]) != {
                a[k]
                for group in choices.values()
                for a in group.values()
                for k in (2 * j, 2 * j + 1)
            }:
                raise ValueError("Wrong set of actions")
            for name, weight in w.items():
                best, expected = profile(row, weight, calc=oracle)
                if selection[name][2 * j : 2 * j + 2] != str(best) * 2:
                    raise ValueError("Bad analytic policy")
                if name == "hierarchy":
                    for arm, digits in selection.items():
                        for i in (2 * j, 2 * j + 1):
                            risk[arm] += expected[int(digits[i])]
            for arm in brier:
                for i in (2 * j, 2 * j + 1):
                    action = selection[
                        "internal" if arm == "hierarchyAtInternal" else arm
                    ][i]
                    val = readout(
                        row,
                        w.get(arm, w["hierarchy"]),
                        action,
                        probes[j][action],
                        calc=oracle,
                    )
                    rec = predictions[seed][arm]
                    if int(rec["bits"][i]) != (val > Fraction(1, 2)) or int(
                        rec["defer"][i]
                    ) != (Fraction(1, 4) <= val <= Fraction(3, 4)):
                        raise ValueError("Oracle prediction mismatch")
                    brier[arm] += (val - targets[j]) ** 2
        report[seed] = {
            "selectedRisk": {k: float(v / (2 * len(history))) for k, v in risk.items()},
            "brier": {k: float(v / (2 * len(history))) for k, v in brier.items()},
        }
    return report
