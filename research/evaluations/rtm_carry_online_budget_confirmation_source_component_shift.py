"""R5662. Independent schedules and paired archives for component-level readouts."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_component as old

mirror, prior = old.mirror, old.old
source, prev, check = old.source, old.prev, old.check
REG = old.REG
LOCK = "6ef4630d65f6900b4e72f69e59f44f73cab74f670955866088154e0be856c45f"
DEST = check.ROOT / "rtm-autoresearch-5662-confirmation-source-component_shift.json"
RAW = DEST.with_suffix(".npz")
A = ((4, 38, 46), (7, 37, 45), (12, 39, 47))
PATHS = (A, tuple(map(mirror.flips.mirror, A)))


def fresh(q, fitted):
    sig, laws = mirror.distributions(q, PATHS)
    previous = {
        mirror.flips.signature(path) for group in mirror.PATHS for path in group
    }
    if len(previous) != 6 or len(previous | set(map(tuple, sig.reshape(-1, 3)))) != 12:
        raise ValueError("Signature reused")
    pairs, hist, params = mirror.generate(laws, q, fitted, run=5662)
    return {
        "signatures": sig,
        "actual": q,
        "laws": laws,
        "pairs": pairs,
        "hist": hist,
        "params": params,
        "fitted": fitted,
    }


def report():
    old.validate()
    prev.verify(old.DEST, LOCK)
    d = json.loads(old.DEST.read_text())
    assert d["registration"] == REG and d["source"] == old.LOCK
    with np.load(old.live.base.RAW) as a:
        f = fresh(a["actual"][3], a["fitted"])
    doc = {k: d[k] for k in ("registration", "archiveCost", "correlation", "cost")}
    doc.update(
        run=5662,
        source=LOCK,
        paths=PATHS,
        actual=f["actual"].tolist(),
        signatures=f["signatures"].tolist(),
        baselineArms=prior.ARMS,
        baselineAxes=json.loads(prior.DEST.read_text())["axes"],
        populationAxes=json.loads(mirror.DEST.read_text())["axes"],
        baselinePrefix="old_",
        populationPrefix="input_",
    )
    comparison = {}
    with np.load(mirror.RAW) as arch:
        np.testing.assert_array_equal(arch["fitted"], f["fitted"])
        for name in check.MODELS:
            f[name + "_predictions"] = arch[name + "_predictions"]
            f[name + "_fixed"] = mirror.risk(f["laws"], f[name + "_predictions"])
            report_signed, values = prior.evaluate(f, name, f["actual"], doc["cost"])
            doc["old_" + name] = report_signed
            comparison.update({name + "_" + k: v for k, v in values.items()})
    doc, raw = old.analyze(f, comparison, doc)
    raw.update({"input_" + k: v for k, v in f.items()})
    raw.update({"old_" + k: v for k, v in comparison.items()})
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "arms",
            "controls",
            "gates",
            "fields",
            "actual",
            "paths",
            "correlation",
            "baselineArms",
        ),
    )
