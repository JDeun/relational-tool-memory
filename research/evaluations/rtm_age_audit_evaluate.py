"""R1085–92. Fixed paired comparisons on intact and shifted times separately."""

import numpy as np
import rtm_age_panel_score as previous


def evaluate(items, y, phase, internal, counts):
    assert len(items) == 4 and y.shape == phase.shape == (4, 32, 64)
    assert np.isin(y, [0, 1]).all() and np.isin(phase, range(5)).all()
    matched = np.asarray([item["matched"] for item in items], bool)
    assert (matched.reshape(4, 2, 16).sum(-1) == 8).all()

    def take(a):
        return np.asarray(a)[matched].reshape(4, 2, 8, 64)

    steps = take(phase)
    assert (steps[:, 1] == 0).all() and (steps[:, 0] > 0).any(-1).all()
    novel = np.array([item["data"]["novel"] for item in items], bool).reshape(4, 32)
    seen = novel[matched].reshape(4, 2, 8)
    assert seen.any() and not seen.all()
    direct = {
        n: np.asarray([item["predictions"][n] for item in items])
        for n in items[0]["predictions"]
    }
    assert len(direct) == 33
    for name in (
        "both",
        "weak",
        "sameOnly",
        "differentOnly",
        "newOnly",
        "replace",
        "reassess",
        "fixedTrust",
    ):
        np.testing.assert_array_equal(
            direct[name][~matched], direct["ignore"][~matched]
        )

    def losses(p):
        assert p.shape == y.shape and p.min() >= 0 and p.max() <= 1
        return take((p - y) ** 2)

    controls = {k: losses(p) for k, p in direct.items()}
    masks = {n: steps == i for i, n in enumerate(previous.NAMES)}
    masks["stable"] = np.broadcast_to(
        (np.arange(2) == 1)[None, :, None, None], steps.shape
    )
    masks["novel"] = np.broadcast_to(seen[..., None], steps.shape)
    full = np.ones_like(steps, bool)

    def test(name, arms, refs):
        assert name in arms
        vs = {
            n: previous.compare(v - arms[name], full, counts)
            for n, v in arms.items()
            if n != name
        }
        phases = {
            r: {
                n: previous.compare(arms[r] - arms[name], mask, counts)
                for n, mask in masks.items()
            }
            for r in refs
        }
        adoption = all(
            s["gain"] >= 0.0005 and s["bounds"][0] > 0 and min(s["families"]) >= 0
            for s in vs.values()
        )
        safe = all(
            s["n"] and s["gain"] >= 0
            for group in phases.values()
            for n, s in group.items()
            if n != "unaffected"
        )
        return {"vs": vs, "phases": phases, "pass": bool(adoption and safe)}

    tests = {"both": test("both", controls, ["reassess"])}
    brier = {n: float(v.mean()) for n, v in controls.items()}
    for model, outputs in internal.items():
        extra = {}
        for key, p in outputs.items():
            np.testing.assert_array_equal(p[~matched], direct["ignore"][~matched])
            extra[model + "_" + key] = losses(p)
        assert len(extra) == 3
        brier.update({n: float(v.mean()) for n, v in extra.items()})
        tests[model] = test(model + "_after", controls | extra, ["reassess", "both"])
    return {
        "matched": int(matched.sum() * 64),
        "ignored": int((~matched).sum() * 64),
        "novel": int(seen.sum() * 64),
        "brier": brier,
        "tests": tests,
    }
