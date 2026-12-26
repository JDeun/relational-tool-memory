"""R8277. Decode each receipt from wording alone and verify paired comparisons."""

from itertools import combinations

import numpy as np
import rtm_repair_memopair_data as p
import rtm_repair_memopairall_policy as allpairs

io, PINS = p.io, p.PINS
DEST = p.file(8277, "verify")
eq = np.testing.assert_array_equal


def compare(wins, group):
    # Each column of totals is one reader. Pick the best direct anew.
    def delta(t):
        base = t[..., 0]
        diff = [base - t[..., i] for i in (1, 2, 7, 21, 6, 4, 3, 8, 5, 9)]
        diff.append((base[..., None] - t[..., 10:21]).min(-1))
        diff.extend([t[..., 23] - base, t[..., 23] - t[..., 22]])
        return np.stack(diff, -1) / 128

    blocks = np.stack([wins[:, group % 8 == idx].sum(1) for idx in range(8)], axis=1)
    draw = np.random.default_rng(827205).integers(8, size=(4096, 8))
    total = np.zeros((2, 4096, 46), int)
    for col in draw.T:
        total += blocks[:, col]
    return delta(blocks.sum(1)), np.percentile(
        delta(total), [2.5, 97.5], axis=1
    ).transpose(1, 2, 0)


def check(d, h, z, all_h):
    lookup = {word: (g, k) for (g, k), word in np.ndenumerate(p.panel())}
    group, kind = np.array([lookup[q] for q in d["conditions"][128:]]).T
    eq(z["kind"], kind)
    eq(z["group"], group)
    eq(d["language"][128:], group // 8)
    pairs = np.argsort(group % 8 * 8 + kind)
    for key, vals in [("bits", d["bits"][128:]), ("damage", d["damage"])]:
        eq(vals[pairs[::2]], vals[pairs[1::2]], err_msg=key)
    a, b, c, t, q = d["bits"][128:].transpose(2, 0, 1)
    tests = [q, a != b, c != t, (a != b) == (c != t)]
    target = np.array([tests[k // 2][i] ^ (k % 2) for i, k in enumerate(kind)])
    eq(z["target"], target)
    states = 4 * q + 2 * (a != b) + (c != t)
    eq(h["states"], np.stack([states] * 2))
    for choice, reply, keep in (
        ("choice", "reply", "keep"),
        ("repChoice", "repReply", "repKeep"),
    ):
        mask = h[choice][..., None] == states[None]
        eq(~mask, z[keep])
        eq(np.stack([target] * 2)[mask].reshape(2, 128), z[reply])
    eq(d["archiveTruth"][h["index"], h["pastChoice"]], z["observed"])
    # The sampled corruption must be a row of the independently frozen grid.
    grid = list(combinations(range(8), 2))
    ix = np.array([grid.index(tuple(sorted(r))) for r in d["damage"]])
    pos = np.arange(128)
    for key in ("choice", "pastChoice", "audit"):
        eq(h[key], all_h[key][:, ix, pos])
    other = all_h["actions"][:, ix, pos]
    eq(h["actions"][..., 10:21], other[..., 0, :])
    eq(h["past"][..., 1:], other[..., 1, :])
    output = np.empty((2, 128, 8, 46), bool)
    for m, i in np.ndindex(2, 128):
        current = h["actions"][m, i, z["reply"][m, i]]
        history = h["past"][m, i, z["observed"][m, i]]
        routed = history if h["audit"][m, i] else current[:, [0, *range(10, 21)]]
        output[m, i] = np.column_stack(
            (current, history[:, 0], routed[:, 0], history[:, 1:], routed[:, 1:])
        )
    correct = (output == target[None, :, :, None]) & z["keep"][..., None]
    wins = correct.sum(axis=2) == 7
    delta, ci = compare(wins, group)
    good = (ci[..., 0] > 0) & (delta >= np.array([2, 2, 8, 8, 8] + [2] * 8) / 128)
    tied = h["tie"] >= 2
    w = wins[..., 0:1]
    changes = (h["top"][:, :, 0] != h["top"][:, :, 1]).sum(1)
    kl = h["kl"].sum(1) / 120
    evidence = good[:, 2:5].all(-1) & h["restored"] & h["general"]
    result = {
        "rows": correct.sum((1, 2)),
        "counts": wins.sum(1),
        "delta": delta,
        "interval": ci,
        "discount": good[:, :2].all(-1),
        "evidence": evidence,
        "internal": good[:, :11].all(-1) & evidence,
        "route": good[:, 11:].all(-1),
        "tied": tied.sum(-1),
        "tiedCounts": (wins & tied[..., None]).sum(1),
        "won": (w & ~wins & tied[..., None]).sum(1),
        "lost": (~w & wins & tied[..., None]).sum(1),
        "generalChanges": changes,
        "generalKL": kl,
        "preserved": (changes <= 1) & (kl <= 0.01),
    }
    for k, v in result.items():
        np.testing.assert_allclose(v, z[k], atol=1e-12, rtol=0, err_msg=k)
    return result


def direct_audit(d, g):
    from rtm_repair_memopair_directcheck import check as validate

    tolerated = np.empty((2, 28), int)
    for j, name in enumerate(p.MODELS):
        raw = io.load(p.file(8273 + j, name), PINS[8273 + j])
        sim = raw["sim"]
        for k, (a, b) in enumerate(combinations(range(8), 2)):
            observed = np.tile(d["archiveTruth"], (128, 1, 1)).astype(int)
            for index in (a, b):
                observed[np.arange(128), sim.argmax(1), index] ^= 1
            tolerated[j, k] = validate(
                sim,
                observed,
                g["choice"][j, k],
                g["pastChoice"][j, k],
                raw["states"],
                g["actions"][j, k],
            )
    return tolerated


def report():
    d = io.load(p.DEST, PINS[8272])
    h = io.load(p.file(8275, "policy"), PINS[8275])
    z = io.load(p.file(8276, "score"), PINS[8276])
    g = io.load(allpairs.DEST, PINS[8281])
    return {
        "run": 8277,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274, 8275, 8276, 8281)],
        "layout": "Wording-derived outcomes and archival bits. Check sampled predictions against all pairs, current and past. Resample matched families.",
    }, {**check(d, h, z, g), "numericTies": direct_audit(d, g)}


if __name__ == "__main__":
    io.save(DEST, *report())
