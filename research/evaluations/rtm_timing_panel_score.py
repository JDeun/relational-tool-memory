"""R1116–23. Test timing transfer on separate usual and shifted environments."""

import numpy as np
import rtm_age_panel_score as prior

MODES = ("direction", "absolute", "flat", "raw")


def draws():
    # Preserve four families with separate stable and dynamic strata.
    idx = np.random.default_rng(111601).integers(8, size=(50000, 4, 2, 8))
    idx = idx + 8 * np.arange(8).reshape(4, 2, 1)
    counts = np.zeros((len(idx), 64))
    np.add.at(counts, (np.arange(len(idx))[:, None], idx.reshape(-1, 64)), 1)
    assert (counts.reshape(-1, 4, 2, 8).sum(-1) == 8).all()
    return counts


def evaluate(items, y, phase, internal, counts):
    assert len(items) == 4 and y.shape == phase.shape == (4, 32, 64)
    assert np.isin(y, [0, 1]).all() and np.isin(phase, range(5)).all()
    matched = np.asarray([e["matched"] for e in items], bool)
    assert (matched.reshape(4, 2, 16).sum(-1) == 8).all()

    def take(a):
        return np.asarray(a)[matched].reshape(4, 2, 8, 64)

    steps = take(phase)
    assert not steps[:, 1].any() and (steps[:, 0] > 0).any(-1).all()
    novel = (
        np.array([e["data"]["novel"] for e in items], bool)
        .reshape(4, 32)[matched]
        .reshape(4, 2, 8)
    )
    assert novel.any() and not novel.all()
    masks = {k: steps == i for i, k in enumerate(prior.NAMES)}
    stable = np.broadcast_to((np.arange(2) == 1)[None, :, None, None], steps.shape)
    masks.update(
        stable=stable,
        dynamic=~stable,
        novel=np.broadcast_to(novel[..., None], steps.shape),
    )
    full = np.ones_like(steps, bool)
    direct = {
        k: np.array([e[field][k] for e in items])
        for field in ("direct", "predictions")
        for k in items[0][field]
    }
    assert len(direct) == 34 and "timing" in direct

    def losses(p):
        assert p.shape == y.shape and 0 <= p.min() <= p.max() <= 1
        return (p - y) ** 2

    controls = {k: losses(p) for k, p in direct.items()}

    def test(name, arms, ref):
        loss = arms[name]
        comparisons = {
            k: prior.compare(take(v - loss), full, counts)
            for k, v in arms.items()
            if k != name
        }
        delta = arms[ref] - loss
        parts = {
            k: prior.compare(take(delta), mask, counts) for k, mask in masks.items()
        }
        wrong = float(delta[~matched].mean())
        ok = (
            all(prior.better(v) for v in comparisons.values())
            and wrong >= 0
            and parts["changedRule"]["bounds"][0] > 0
            and all(
                parts[k]["n"] > 0 and parts[k]["gain"] >= 0
                for k in parts
                if k != "unaffected"
            )
        )
        return {
            "pass": bool(ok),
            "reference": ref,
            "mismatchedGain": wrong,
            "phases": parts,
            "vs": comparisons,
        }

    tests = {"timing": test("timing", controls, "age_legacy")}
    brier = {k: float(take(a).mean()) for k, a in controls.items()}
    for m, preds in internal.items():
        assert set(preds) == set(MODES)
        extra = {m + "_" + k: losses(p) for k, p in preds.items()}
        brier.update({n: float(take(a).mean()) for n, a in extra.items()})
        record = test(m + "_direction", controls | extra, "timing")
        record["faultVsUnrestricted"] = prior.compare(
            take(extra[m + "_raw"] - extra[m + "_direction"]),
            masks["inspectionFault"],
            counts,
        )
        tests[m] = record
    return {
        "matched": int(full.sum()),
        "ignored": int((~matched).sum() * 64),
        "tests": tests,
        "brier": brier,
        "timingVsLegacy": tests["timing"]["vs"]["age_legacy"],
    }
