"""R9425. Verify duplicate rejection, observations and process-wise cost gates."""

import numpy as np
import rtm_repair_memodaydistinct_measure as m
from rtm_repair_memodaycompact_kernel import compile_new
from rtm_repair_memodayrestart_verify import check_arm, close, eq


def reject_duplicates():
    old = np.ones(32, np.int64)
    masks = np.stack([np.arange(32) < 16, np.arange(32) % 2 == 0])
    for use_set in (False, True):
        for i in range(1, 8):
            order = np.arange(8)
            order[i] = order[0]
            try:
                compile_new(old, -old, order, masks, use_set=use_set)
            except ValueError:
                continue
            raise AssertionError("Duplicate order accepted")


def report():
    prev = m.prior.source.read(9417)
    ref = m.prior.read(9420)
    r, s = m.read(9423), m.read(9424)
    reject_duplicates()
    eq(r["sequence"], np.random.default_rng(942301).permutation(np.arange(32) % 2))
    eq(len(np.unique(r["pid"])), 64)
    for j in range(2):
        eq(r["variant"][j], j)
        for k in (*m.prior.FIELDS, "packed", "group", "index", "runOrder", "start"):
            eq(r[k][j], ref[k])
        check_arm(
            prev,
            {k: r[k][j] for k in ref},
            {
                k: s[k][j]
                for k in (
                    "long",
                    "repeat",
                    "setup",
                    "p50",
                    "lookup",
                    "p95",
                    "cost",
                    "ratio",
                    "interval",
                    "budget",
                )
            },
            942401,
        )
        eq(s["loads"][j], np.count_nonzero(r["loaded"][j, :, 0], axis=0))
    x, y = r["prep"][:, :, 0, 2, 0]
    rows = np.random.default_rng(942401).integers(32, size=(4096, 32))
    freq = np.stack([np.bincount(row, minlength=32) for row in rows])
    close(s["firstRatio"], y.sum() / x.sum())
    close(s["bounds"], np.quantile((freq @ y) / (freq @ x), [0.025, 0.975]))
    eq(s["faster"], y.sum() < 32 * 10**6 and s["bounds"][1] <= 0.10)
    return {
        "run": 9425,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9417, 9420, 9423, 9424)],
        "layout": "Paired worker reconstruction, duplicate refusal, bitwise preserved observations, posterior signs, preparation and timing gates.",
    }, {
        "reproduced": np.asarray(True),
        "faster": s["faster"],
        "budget": s["budget"][1],
        "passed": np.asarray(s["faster"] and s["budget"][1].all()),
    }


if __name__ == "__main__":
    m.io.save(m.file(9425, "verify"), *report())
