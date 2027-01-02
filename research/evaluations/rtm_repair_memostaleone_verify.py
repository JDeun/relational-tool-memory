"""R8262. Rebuild every corrupted direct control without moving the probe."""

import numpy as np
import rtm_repair_memostaleone_policy as p
from rtm_repair_memostaleone_check import check
from rtm_repair_memostaleone_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8262, "verify")


def report():
    d = io.load(p.p.DEST, PINS[8254])
    h = io.load(p.p.file(8257, "policy"), PINS[8257])
    base = io.load(p.p.file(8258, "score"), PINS[8258])
    s = io.load(p.DEST, PINS[8260])
    z = io.load(p.file(8261, "score"), PINS[8261])
    a = np.empty((2, 128, 8, 30), bool)
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8255 + j, name), PINS[8255 + j])
        r = replay(x["emb"], d["bits"], d["train"], h["choice"][j])
        np.testing.assert_array_equal(r["index"], s["index"][j])
        np.testing.assert_allclose(r["peak"], x["stalePeak"], atol=1e-11, rtol=0)
        np.testing.assert_allclose(r["direct"], s["margins"][j], atol=1e-10, rtol=0)
        v = x["logits"].argmax(-1).reshape(128, 8, 2, 14)
        for i, y in enumerate(base["reply"][j]):
            for bit in (0, 1):
                row = np.column_stack(
                    (
                        v[i, :, bit, 9],
                        v[i, :, bit, 11],
                        v[i, :, 1 - bit, 9],
                        v[i, :, bit, 10],
                        h["topRule"][j, i, bit, :, 9],
                        v[i, :, bit, 0],
                        r["direct"][i, bit] > 0,
                    )
                )
                np.testing.assert_array_equal(row, s["actions"][j, i, bit])
                if bit == y:
                    a[j, i] = row
    result = check(a, base["target"], base["keep"], base["group"], h["restored"], z)
    np.testing.assert_array_equal(result["counts"][:, 5], base["counts"][:, 0])
    return {
        "run": 8262,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8254, 8255, 8256, 8257, 8258, 8260, 8261)],
        "layout": "Direct predictions from reconstructed profiles, both replies and paired intervals after changing the single closest record.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
