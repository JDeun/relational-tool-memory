"""R8250. Replay all audits and rebuild the unverified query's gap independently."""

import numpy as np
import rtm_repair_memoselectreport_policy as p
from rtm_repair_memobudgetask_replay import replay as old
from rtm_repair_memoselectreport_check import check
from rtm_repair_memoselectreport_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8250, "verify")


def reconstruct(h):
    gap = np.empty((2, 128), float)
    for j, i in np.ndindex(2, 128):
        q = int(h["choice"][j, i])
        index = list(h["states"][j, i]).index(q)
        direction = [q // 4, (q // 2) % 2, q % 2, int((q // 2) % 2 == q % 2)]
        logits = h["scores"][j, i, 1, index, 7].reshape(4, 2)
        yes = max(float(logits[k, b]) for k, b in enumerate(direction))
        no = max(float(logits[k, 1 - b]) for k, b in enumerate(direction))
        gap[j, i] = abs(yes - no)
    return gap


def report():
    d = io.load(p.p.DEST, PINS[8239])
    raw = io.load(p.p.file(8242, "policy"), PINS[8242])
    z = io.load(p.p.previous.file(8234, "score"), PINS[8234])
    h = io.load(p.DEST, PINS[8248])
    score = io.load(p.file(8249, "score"), PINS[8249])
    gap = reconstruct(raw)
    np.testing.assert_array_equal(gap, h["gap"])
    mass = replay(gap)
    np.testing.assert_allclose(mass, h["weights"], rtol=0, atol=1e-12)
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(j + 8240, name), PINS[j + 8240])
        table = old(d, x, raw, j)["table"]
        np.testing.assert_array_equal(table, h["table"][j])
    return {
        "run": 8250,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8234, 8239, 8240, 8241, 8242, 8248, 8249)],
        "layout": "Replay diagnostic scores, no-check and two report tables, probabilities, coupled intervals and gates.",
    }, check(mass, h["table"], z["reply"], z["target"], z["keep"], z["group"], score)


if __name__ == "__main__":
    io.save(DEST, *report())
