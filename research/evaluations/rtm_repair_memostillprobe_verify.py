"""R8367. Enumerate first and second replies and replay frozen write decisions."""

from math import log

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillprobe_data as d
from rtm_repair_memostillprobe_check import check

io, PINS = d.io, d.PINS
DEST = d.file(8367, "verify")
eq = np.testing.assert_array_equal
_RULES = np.unpackbits(
    np.array([15, 240, 51, 204, 85, 170, 102, 153], dtype=np.uint8)[:, None],
    axis=1,
    bitorder="little",
)


def _questions(candidates, support):
    """Find the prior test and the two within-group splits by enumeration."""
    inside = candidates[support[candidates]]
    outside = candidates[~support[candidates]]
    eq((len(inside), len(outside)), (2, 2))
    audit, split = [], []
    for state in range(8):
        a = _RULES[inside, state]
        b = _RULES[outside, state]
        if a[0] == a[1] and b[0] == b[1] and a[0] != b[0]:
            audit.append(state)
        if a[0] != a[1] and b[0] != b[1]:
            split.append(state)
    eq((len(audit), len(split)), (1, 2))
    return audit + split


def _order(scores, candidates, support):
    def rank(rule):
        value = 8 * scores[rule] + (log(3) if support[rule] else 0)
        return -value, rule

    return sorted(candidates, key=rank)


def replay(catalog, gate, extra, j):
    """Rebuild each policy branch using only the evidence available to it."""
    for name in ("choice", "support"):
        eq(catalog[name], gate[name])
    shape = (256, 2, 2)
    pick = np.empty((*shape, 11), dtype=np.int64)
    rules = np.empty((*shape, 2, 11), dtype=np.int64)
    actions = np.empty((*shape, 2, 8, 11), dtype=bool)
    for i in range(256):
        states = gate["states"][i]
        old = catalog["support"][i]
        scores = gate["scores"][j, i]
        for first in (0, 1):
            agree = _RULES[:, catalog["choice"][i]] == first
            eq(agree, catalog["agree"][i, first])
            ids = np.flatnonzero(agree)
            probes = _questions(ids, old)
            eq(probes, catalog["probes"][i, first])
            recorded = gate["slot"][j, i, first].tolist()
            missing = int(extra["missing"][i, first])
            eq(sorted([*recorded, missing]), ids)
            eq(old[missing], False)
            writes = dict(zip(recorded, gate["writes"][j, i, first], strict=True))
            fourth = extra[f"fourth{first}"][i]
            writes[missing] = fourth[:, 1] > fourth[:, 0]
            for mode, valid in enumerate((old, ~old)):
                ranks = [_order(row, ids, valid) for row in scores]
                # Question 0 tests history. Question 1 is the first split.
                adaptive = [int(valid[r[0]] == valid[r[1]]) for r in ranks]
                plan = [adaptive[0], 0, 1, 2, 3, *adaptive, 0, 1, 2]
                pick[i, mode, first] = plan
                for arm, question in enumerate(plan):
                    ranked = ranks[arm - 5] if arm in (6, 7) else ranks[0]
                    for second in (0, 1):
                        chosen = next(
                            rule
                            for rule in ranked
                            if question == 3 or _RULES[rule, probes[question]] == second
                        )
                        rules[i, mode, first, second, arm] = chosen
                        actions[i, mode, first, second, :, arm] = (
                            writes[chosen] if arm < 5 else _RULES[chosen, states]
                        )
    return {"pick": pick, "rules": rules, "actions": actions}


def answers(catalog, gate, z):
    """Check all three potential validator replies against the displayed truth."""
    states = gate["states"]
    eq(np.sort(states, axis=1), np.tile(np.arange(8), (256, 1)))
    eq(z["keep"], states != catalog["choice"][:, None])
    canonical = np.take_along_axis(z["target"], states.argsort(axis=1), axis=1)
    rows = np.arange(256)
    eq(canonical[rows, catalog["choice"]], z["reply"])
    probes = catalog["probes"][rows, z["reply"]]
    return np.take_along_axis(canonical, probes, axis=1)


def verify(catalog, gate, extra, a, z, score, j):
    tree = replay(catalog, gate, extra, j)
    for name, value in tree.items():
        eq(value, a[name][j])
    truth = answers(catalog, gate, z)
    eq(truth, score["answers"])
    success = np.empty((256, 2, 11), dtype=bool)
    asked = np.zeros((2, 11, 4), dtype=np.int64)
    for i, first in enumerate(z["reply"]):
        keep = z["keep"][i]
        for mode, arm in np.ndindex(2, 11):
            question = tree["pick"][i, mode, first, arm]
            asked[mode, arm, question] += 1
            # Skip uses the same prediction in either branch and reads no reply.
            second = 0 if question == 3 else int(truth[i, question])
            actual = tree["actions"][i, mode, first, second, :, arm]
            success[i, mode, arm] = np.array_equal(actual[keep], z["target"][i, keep])
    eq(success, score["success"][j])
    eq(asked, score["asked"][j])
    model = {k: v[j] for k, v in score.items() if k != "answers"}
    return {"success": success, "asked": asked, **check(success, z["group"], model)}


def report():
    catalog = io.load(d.DEST, PINS[8362])
    gate = io.load(h.DEST, PINS[8353])
    a = io.load(d.file(8365, "policy"), PINS[8365])
    z = io.load(h.p.file(8354, "score"), PINS[8354])
    score = io.load(d.file(8366, "score"), PINS[8366])
    models = []
    for j, name in enumerate(d.MODELS):
        extra = io.load(d.file(8363 + j, name), PINS[8363 + j])
        np.testing.assert_allclose(
            extra["scores"], gate["scores"][j], rtol=0, atol=1e-9
        )
        eq(extra["common"].argmax(-1), gate["writes"][j, :, 0, 0])
        models.append(verify(catalog, gate, extra, a, z, score, j))
    return {
        "run": 8367,
        "registration": d.REG,
        "sources": [PINS[n] for n in (8353, 8354, 8362, 8363, 8364, 8365, 8366)],
        "layout": "Reconstruct every question, rule and write from the four compatible candidates. Score each selected path on the seven states outside the first probe.",
    }, {"answers": answers(catalog, gate, z), **h.stack(models)}


if __name__ == "__main__":
    io.save(DEST, *report())
