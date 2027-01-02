"""R8742. Rebuild reference choices, cache activity and deadlines in arrival order."""

import numpy as np
import rtm_repair_memodaydefer_data as old
import rtm_repair_memodayorder_data as data
from rtm_repair_memodaybytes_check import _access
from rtm_repair_memodaydefer_check import verify_calls
from rtm_repair_memodaydefer_reference import verify_reference
from rtm_repair_memodayorder_stats import recount
from rtm_repair_memodaywork_verify import independent

eq = np.testing.assert_array_equal


def check(i, public, ep, raw, lock, score):
    signs = verify_calls(public, ep, old.read(8721))
    reference, target = verify_reference(public, ep, signs)
    eq(target, score["target"])
    logits = old.prior.read(8704 + i)["off"]
    swap = old.prior.read(8702)["swap"]
    a, b = (logits[:, :2] + logits[swap, :2]).T
    pick = np.where(signs[..., 0] == signs[..., 1], signs[..., 0] < 0, a < b)
    off = ep["dates"][public["orders"] // 4, pick.astype(int)]
    expected = np.concatenate([reference[i, [0, 0, 0, 2, 3]], off[None]])
    eq(lock["expected"][i], expected)
    visits = public["visits"]
    v = recount(raw, expected, target, visits)
    for key, x in v.items():
        np.testing.assert_allclose(x, score[key][i], rtol=1e-12, atol=1e-10)
    for k in ("misses", "evictions", "peak"):
        eq(raw[k][:, :, -1], score[k][i])
    for k in ("incBytes", "allocated", "reserved"):
        eq(raw[k].max(-1), score[k][i])
    for k in ("energyJ", "durationS", "rssPeak", "pssEnd", "setupS"):
        eq(raw[k], score[k][i])
    start, stop = np.moveaxis(raw["mJ"], 2, 0)
    eq(
        raw["energyJ"],
        np.where((start >= 0) & (stop > start), (stop - start) / 1000, -1.0),
    )
    eq(raw["mJ"][4], -1)
    assert np.all(raw["durationS"] * 1000 >= v["wallMs"])
    valid = (v["mismatch"].sum(-1) == 0) & (v["restored"] == 256)
    eq(score["valid"][i], valid)
    batches, _ = _access(public, ep)
    payload = ((8204, 1045), (13320, 1684))[i]
    for t, seq in enumerate(visits):
        ordered = []
        for k, (p, b) in enumerate(seq):
            eq(lock["observed"][i, :, t, p, 8 * b : 8 * b + 8], raw["pred"][:, t, k])
            ordered.append(batches[32 * p + b])
        for m, n in enumerate((*payload, 8, 8, 8, 8)):
            w = independent(
                ordered, public["test"], n, 262144, public["lengths"][i], m == 4
            )
            eq(lock["work"][i, m, t], w[:, [0, 2, 3]])
            eq(score["work"][i, m, t], w[:, [0, 2, 3]].sum(0))
            eq(raw["misses"][m, t], np.cumsum(w[:, 0]))
            if m >= 2:
                gate = (
                    valid[1, t]
                    and valid[m, t]
                    and v["correctPerSecond"][1, t] > v["correctPerSecond"][m, t]
                )
                gate = gate and all(
                    v[k][1, t] >= v[k][m, t] for k in ("hits", "within500")
                )
                eq(
                    score["against"][i, m - 2, t],
                    gate and v["batchMs"][1, t, 1] <= v["batchMs"][m, t, 1],
                )
    wall = v["wallMs"][1] / v["wallMs"][0]
    first, second = v["joulesPerCorrect"][:2]
    ratio = np.asarray(
        [b / a if a > 0 and b > 0 else -1.0 for a, b in zip(first, second, strict=True)]
    )
    np.testing.assert_allclose(score["timeRatio"][i], wall)
    np.testing.assert_allclose(score["jouleRatio"][i], ratio)
    win = (
        raw["misses"][1, 0, -1] < raw["misses"][0, 0, -1]
        and wall[0] <= 0.8
        and 0 < ratio[0] <= 0.8
        and v["batchMs"][1, 0, 1] <= v["batchMs"][0, 0, 1]
    )
    stable = all(wall[k] <= 1.1 and 0 < ratio[k] <= 1.1 for k in (1, 2))
    eq(score["globalGain"][i], win)
    eq(score["stable"][i], stable)
    eq(score["compression"][i], win and stable and valid[:2].all())
    eq(
        score["pointMatch"][i],
        (lock["observed"][i, 1] == lock["observed"][i, 2]).sum((1, 2)),
    )


def report():
    public, ep, lock, score = map(data.read, [8736, 8737, 8740, 8741])
    for i in range(2):
        check(i, public, ep, data.read(8738 + i), lock, score)
    return {
        "run": 8742,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (*range(8702, 8707), 8721, *range(8736, 8742))
        ],
        "layout": "Reconstructed choices, visits, deadlines, payloads, source-off and point-only predictions.",
    }, {
        "compression": np.array(score["compression"].all()),
        "against": score["against"].all((0, 2)),
        "samePoints": np.array((score["pointMatch"] == 1024).all()),
        "valid": np.array(score["valid"].all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8742, "verify"), *report())
