"""R8337. Rebuild admissible worlds, request identities and complete predictions."""

import numpy as np
import rtm_repair_memotwin_policy as h
from rtm_repair_memotwin_bound import audit

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8337, "verify")
eq = np.testing.assert_array_equal


def inspect(v, a, z):
    b = audit(v["episode"])
    for k in ("choice", "follow", "support", "near"):
        eq(a["tree" + k], b[k])
    y = v["episode"]
    fields = {s: (g, k) for (g, k), s in np.ndenumerate(p.panel())}
    group, kind = np.array([fields[s] for s in v["conditions"][128:]]).T
    eq(group, z["group"])
    eq(group // 8, v["language"][128:])
    eq(kind ^ 1, z["rule"])
    eq((kind ^ 1) == b["near"], z["near"])
    bits = v["bits"][128:]
    states = a["states"]
    for i in range(128):
        same = (y == y[i]).all(1) & (group == group[i])
        eq(np.sort(kind[same] ^ 1), np.flatnonzero(b["support"][i]))
        eq(bits[same], np.tile(bits[i], (4, 1, 1)))
        for bit in (0, 1):
            eq((z["reply"][same] == bit).sum(), 2)
        probe = b["choice"][i]
        one = int(z["reply"][i])
        two = int(z["second"][i])
        follow = b["follow"][i, one]
        eq(z["keep"][i], states[i] != probe)
        eq(z["remain"][i], (states[i] != probe) & (states[i] != follow))
        eq(z["target"][i, states[i] == probe], one)
        eq(z["target"][i, states[i] == follow], two)
        remaining = b["support"][i].copy()
        base = h.table()
        remaining &= (base[:, probe] == one) & (base[:, follow] == two)
        eq(np.flatnonzero(remaining), [kind[i] ^ 1])
        eq(z["target"][i], base[kind[i] ^ 1, states[i]])
        eq(z["rule"][i], a["treeresolved"][i, one, two])
    return b


def report():
    v = io.load(p.DEST, PINS[8332])
    a = io.load(h.DEST, PINS[8335])
    z = io.load(p.file(8336, "score"), PINS[8336])
    inspect(v, a, z)
    evidence = []
    for j in range(2):
        x, _ = h.raw(j)
        eq(x["generalMax"], 0)
        eq(x["testLogits"][:, :, 0], x["testLogits"][:, :, 2])
        proof = np.zeros((128, 6), bool)
        for i in range(128):
            bit = int(z["reply"][i])
            second = int(z["second"][i])
            neutral = x["blindLogits"][x["inverse"][i], :, bit]
            initial = x["testLogits"][i, :, 5]
            one = x["testLogits"][i, :, bit]
            both = x["testLogits"][i, :, 10 + 2 * bit + second]
            for k, pair in enumerate((initial, neutral, one, both, both, both)):
                use = [
                    np.ones(8, bool),
                    z["keep"][i],
                    z["keep"][i],
                    z["remain"][i],
                    np.ones(8, bool),
                    ~z["remain"][i],
                ][k]
                proof[i, k] = np.array_equal(
                    (pair[:, 1] > pair[:, 0])[use], z["target"][i, use]
                )
        eq(proof, z["success"][j])
        eq(proof.sum(0), z["counts"][j])
        eq(proof[:, 3].sum() >= 126, z["passed"][j])
        evidence.append(proof)
    return {
        "run": 8337,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8332, 8333, 8334, 8335, 8336)],
        "layout": "Decode wording independently, verify equal public inputs and both receipts, and reconstruct the per-state utility from model logits.",
    }, {"success": np.stack(evidence), "counts": np.stack(evidence).sum(1)}


if __name__ == "__main__":
    io.save(DEST, *report())
