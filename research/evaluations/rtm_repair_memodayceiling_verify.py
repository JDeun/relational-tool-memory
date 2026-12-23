"""R8562. Check all source substitutions and the residual error bound by enumeration."""

import numpy as np
import rtm_repair_memodayceiling_policy as data
from rtm_repair_memodayceiling_audit import audit
from rtm_repair_memodaycontext_recount import _recover


def report():
    x = data.read(8560)
    score = data.read(8561)
    order = np.random.default_rng(855301).permutation(256)
    _recover({**x, "test": x["fresh"]}, "test")
    np.testing.assert_array_equal(x["previous"], data.base.read(8554)["versions"][0])
    np.testing.assert_array_equal(
        x["exhaustive"], [(i, j) for i in range(8) for j in range(8) if i != j]
    )
    checks = []
    for m, n in enumerate((8555, 8556)):
        raw = data.base.read(n)
        np.testing.assert_array_equal(raw["tables"], x["tables"][m])
        np.testing.assert_array_equal(raw["choices"], x["sources"][m, 2])
        for a, b in ((0, 2), (3, 0)):
            np.testing.assert_array_equal(x["previousPred"][m, a], raw["grid"][:, b, 0])
        per = []
        for t, k in enumerate(data.PANELS):
            r = audit(raw["tables"], raw["choices"], x[k], order)
            np.testing.assert_array_equal(score["hits"][t, m], r["hits"])
            np.testing.assert_array_equal(score["fixedWrong"][t, m], r["fixedWrong"])
            np.testing.assert_array_equal(score["fixedCount"][m], r["fixedCount"])
            den = len(x[k]) * np.array([256, 128])
            np.testing.assert_array_equal(
                score["refuted"][t, m], 50 * (r["hits"][:, 4] - r["hits"][:, 3]) < den
            )
            if r["hits"][0, 4] != (256 - r["fixedWrong"]) * len(x[k]):
                raise AssertionError("The bound must be tight on every order")
            per.append(r["hits"])
        checks.append(np.stack(per))
    np.testing.assert_array_equal(x["freshPred"], x["restoredPred"])
    np.testing.assert_array_equal(score["restoreError"], 0)
    return {
        "run": 8562,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8554, 8555, 8556, 8560, 8561)],
        "layout": "Model, panel, total or paired metric, method including unattainable oracle for nonfixed decisions. Enumerate all alternatives from the original stored tables.",
    }, {
        "recount": np.stack(checks),
        "changed": (x["wrongPred"] != x["restoredPred"]).sum(axis=(-1, -2)),
    }


if __name__ == "__main__":
    data.io.save(data.file(8562, "verify"), *report())
