"""R1619. Matched reader substitutions and timing controls on the same histories."""

import json
from itertools import product

import numpy as np
import rtm_carry_dual as study
import torch

LOCK = "91756de917e68c4bad288e62177d75cec2bcf5f2e449b01a44ba56cce1687b8f"
OLD = "84765152cad95d143949ec7585bab388de33d80131fdb8f9f348a24fc77e063f"
b, direct, paired = study.b, study.prior.direct, study.prior.paired


def load():
    assert b.decoder.sha256_file(study.PATH) == LOCK
    with np.load(study.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["readers"]) == study.READERS
            and tuple(f["policies"]) == study.POLICIES
        )
        assert (
            str(f["temporarySource"]) == study.prior.LOCK
            and str(f["carrySource"]) == study.split.study.earlier.LOCK
        )
        return f["instant"], f["persistent"], f["always"], f["gates"]


def controls(row):
    panels = [row["panels"][k] for k in direct.phases.IDS]
    keys = set(panels[0]["margins"]) - {"best908"}
    assert len(keys) == 284
    extra = {
        k: np.array([r["brier"] + r["margins"][k] for r in panels])
        for k in sorted(keys)
    }
    extra["timedCause"] = np.array([p["brier"] for p in panels])
    return extra


def report():
    instant, carry, always, gates = load()
    path = study.PATH.with_name("rtm-autoresearch-1617-timed-cause.json")
    assert b.decoder.sha256_file(path) == OLD
    old = json.loads(path.read_bytes())["models"]
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    weights = paired.draws()
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "stable": phase == 0,
        "change": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
        "persistent": gates[0],
        "temporary": ~gates[0],
    }
    rows = {}
    for i, m in enumerate(study.split.MODELS):
        readers = {"internal": i, "linear": 3, "bilinear": 4, "off": 5}
        preds = {}
        for j, policy in enumerate(study.POLICIES):
            for a, c in product(readers, repeat=2):
                key = f"{policy}_{a}_{c}"
                preds[key] = study.combine(
                    gates[j], instant[readers[a]], carry[j, readers[c]]
                )
            np.testing.assert_allclose(
                preds[policy + "_off_off"], base, rtol=0, atol=1e-12
            )
        p = preds.pop("before_internal_internal")
        loss = (p - y) ** 2
        extra = controls(old[m])
        for k, v in (("timedCause", instant[i]), ("select_always", always[i])):
            # The R1608 primary is archived under select_always in R1610.
            np.testing.assert_allclose(
                extra[k], ((v - y) ** 2).mean((1, 2)), rtol=0, atol=1e-12
            )
        for k, v in preds.items():
            extra["dual_" + k] = ((v - y) ** 2).mean((1, 2))
        assert len(extra) == 332
        row = direct.compare(
            p, base, y, t, phase, novel, extra, original=x[..., 1].sum(-1)
        )
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        refs = {"instant": instant[i], "always": always[i], "removed": base}
        same = [f"before_{a}_{c}" for a, c in product(("linear", "bilinear"), repeat=2)]
        for k in [
            *same,
            "before_internal_off",
            "before_off_internal",
            "after_internal_internal",
            "lag_internal_internal",
            "before_internal_bilinear",
            "before_bilinear_internal",
        ]:
            refs[k] = preds[k]
        diff = {k: (v - y) ** 2 - loss for k, v in refs.items()}
        np.testing.assert_allclose(
            diff["before_internal_off"] + diff["before_off_internal"],
            diff["removed"],
            atol=1e-12,
            rtol=0,
        )
        stats = {
            k: {s: paired.estimate(z, weights, mask) for s, mask in masks.items()}
            for k, z in diff.items()
        }
        rows[m] = row | {
            "controls": len(extra),
            "paired": stats,
            "both": all(float(diff[k].mean()) > 0 for k in ("instant", "always")),
            "direct": all(float(diff[k].mean()) > 0 for k in same),
        }
    focus = [rows[m] for m in ("olmo-1b", "qwen-2b")]
    return {
        "run": 1619,
        "forecasts": LOCK,
        "controls": OLD,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "predictionMet": all(r["both"] for r in focus)
        and any(r["direct"] for r in focus),
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
