"""R6178. Independent readout reconstruction, intervention receipts, and population risk."""

from itertools import permutations

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_triplet_detail as detail

rewire = detail.rewire
score = detail.score
actions = score.actions
policy = detail.policy
data = detail.data
PINS = detail.PINS
io = detail.io
eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


def recover(keys, bins, weights, table):
    bits = (np.arange(4096)[:, None] >> np.arange(12)) & 1
    logits = (bits @ weights)[keys]
    exp = np.exp(logits - logits.max(-1, keepdims=True))
    attn = exp / exp.sum(-1, keepdims=True)
    return (attn * np.tanh(table.astype(float))[bins]).sum(-1), attn


def check_model(a, pre, z, r, i):
    n = len(a[pre + "_pair"])
    keys, bins = policy.encode(a, pre)
    _, rotated = policy.encode(a, pre, "rotate")
    _, damaged = policy.encode(a, pre, "damage")
    e = a[pre + "_order"]
    triples = np.array(list(permutations(range(e.shape[1]), 3)))
    true = (e[:, triples] // 3 == e[:, triples[:, :1]] // 3).all(-1)
    eq(true.sum(1), np.full(n, 2 * e.shape[1]))
    raw = a[pre + "_raw"]
    base = z["base"][a[pre + "_pair"]] / z["scale"]
    for j in range(2):
        v = z[pre + "_signals"][j]
        eq(v[0], v[-1])
        eq(v[0, :, 0], raw)
        eq(v[1], v[0] * [1, 0])
        eq(v[2], v[0] * [0, 1])
        eq(v[3], np.zeros_like(v[0]))
        scores = z[pre + "_score"][j]
        y = z[pre + "_logits"][j]
        margin = y[..., 0] - y[..., 1]
        close(scores[:6], ((margin[..., 0] - margin[..., 1]) / 2)[:6])
        eq(y[0], y[7])
        close(
            y[3],
            z["capture_logits"][:12].reshape(6, 2, 2)[a[pre + "_pair"]],
            rtol=0,
            atol=0.001,
        )
        for h, name in enumerate(rewire.LEARNERS):
            w = z[name + "Mem_weight"][j]
            t = z[name + "Mem_values"][j]
            val, attn = recover(keys, bins, w, t)
            mass = (attn * true).sum(-1)
            close(
                mass, r["mass"][policy.COHORTS.index(pre), j, i, h], atol=1e-12, rtol=0
            )
            if name == "joint":
                close(val, v[0, :, 1], atol=2e-6)
                close(np.tanh(t)[bins].mean(1), v[4, :, 1], atol=2e-6)
                for k, b in ((5, rotated), (6, damaged)):
                    close((attn * np.tanh(t)[b]).sum(1), v[k, :, 1], atol=2e-6)
            else:
                x = np.column_stack([raw, val, base])

                def layer(u, key, j=j):
                    return u @ z[key + "weight"][j].T + z[key + "bias"][j]

                pred = (
                    layer(x, "logistic_")
                    if h == 1
                    else layer(np.tanh(layer(x, "outside_0.")), "outside_2.")
                )
                close(pred[:, 0], scores[h + 5], atol=1e-4, rtol=1e-5)


def check_receipts(a, p, b, s, pre, paths):
    buy = p[pre + "_buy"]
    first = p[pre + "_first"]
    prob = p[pre + "_prob"]
    eq(first, prob >= 0.5)
    eq(buy, np.maximum(prob, 1 - prob) < 0.86)
    fault, flip = np.indices((2, 2))
    for j in range(2):
        paid = np.broadcast_to(buy[j, ..., None, None], b[pre + "_seen"][j].shape)
        ix = b[pre + "_probeIndex"][j]
        text = b[pre + "_text"][j]
        eq(paid, ix >= 0)
        eq(text[ix[paid]] == "", np.broadcast_to(fault, paid.shape)[paid] == 1)
        eq(b[pre + "_seen"][j], np.where(paid, 2 * (fault ^ flip) - 1, 0))
        y = first[j, ..., None, None] == fault
        eq(text[b[pre + "_initialIndex"][j]] == "", np.broadcast_to(y, paid.shape))
        eq(text[b[pre + "_finalIndex"][j]] == "", np.where(paid, flip == 0, y))
    hist = score.canonical(a, pre).reshape(-1, paths, 3)
    # Each internal orientation occurs four ways per path given its parity.
    rate = (1 + 0.9**3) / 2
    even = hist.prod(-1) == 1
    pos = np.where(even, rate, 1 - rate).prod(-1)
    neg = np.where(even, 1 - rate, rate).prod(-1)
    weight = (pos + neg) / (12 * 4**paths)
    close(weight.sum(), 1)
    trust = (0.95 * pos + 0.05 * neg) / (pos + neg)
    target = np.where(a[pre + "_raw"] == 1, trust, 1 - trust)
    acc = np.where(first, target, 1 - target)
    fail = np.where(buy, 0.1, 1 - acc)
    metrics = np.stack(
        [
            v @ weight
            for v in (
                acc,
                (prob - target) ** 2 + target * (1 - target),
                buy,
                fail,
                fail + 0.04 * buy,
            )
        ],
        -1,
    )
    close(metrics, s["avg"][paths - 2], atol=1e-12, rtol=0)
    return int(b[pre + "_success"].size), int(np.count_nonzero(b[pre + "_seen"]))


def main():
    mods = (
        (6170, data),
        (6173, policy),
        (6174, actions),
        (6175, score),
        (6176, rewire),
        (6177, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, p, b, s, r, d = [io.load(m.DEST, PINS[n]) for n, m in mods]
    for i in range(2):
        z, _ = policy.fitted(i)
        for pre in policy.COHORTS:
            check_model(a, pre, z, r, i)
    for paths, pre in enumerate(policy.COHORTS, 2):
        print(pre, "graded, purchased", check_receipts(a, p, b, s, pre, paths))
    print(
        "Controls",
        d["controls"].all(),
        "success",
        d["success"],
        "distinct",
        d["distinct"],
    )


if __name__ == "__main__":
    main()
