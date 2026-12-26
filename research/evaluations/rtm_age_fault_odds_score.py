"""R1093–94. Paired evaluation and oracle limits on the same two history panels."""

import json

import numpy as np
import rtm_age_confirm_bound as bound
import rtm_age_fault_odds as study
import torch

score, b = study.score, study.b
LOCK = "bceec959dae98d9c014e0fa2f1c4f554a4935faf44f6686b3657408cd4f894b5"


def evaluate(losses, phase, z, mask, y, ref):
    key = "fault_bilinear"
    own = losses[key]
    vs = {}
    for k, baseline in losses.items():
        if k == key:
            continue
        r = score.trial.audited.inference.compare(baseline - own, y.ndim == 5)
        r["pass"] = bool(
            r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
        )
        vs[k] = r
    phases = [float((losses[ref] - own)[phase == i].mean()) for i in range(5)]
    brier = {n: float(v.mean()) for n, v in losses.items()}
    best = min(brier, key=brier.get)
    limits = {}
    for cap in bound.CAPS:
        oracle = bound.envelope(z, y.ravel(), mask, cap)
        if cap == 0:
            np.testing.assert_allclose(
                oracle["both"], losses[ref].ravel(), atol=1e-10, rtol=0
            )
        limits[str(cap)] = {n: brier[best] - float(v.mean()) for n, v in oracle.items()}
    return {
        "vs": vs,
        "phaseVsOff": phases,
        "brier": brier,
        "best": best,
        "oracleVsBest": limits,
        "pass": min(phases[1:]) >= 0 and all(v["pass"] for v in vs.values()),
    }


def report():
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == LOCK and doc == study.prepare()
    raw, confirmed, panels = score.controls()
    result = {}
    for condition, rows, ref, number in (
        ("original", raw, "reassess", 1074),
        ("confirmed", confirmed, "both", 1082),
    ):
        x = study.encode(rows)
        assert study.digest(x) == doc["held"][condition]
        z = study.direct.fit.masses(torch.tensor(x, dtype=torch.float64)).numpy()
        _, d, _ = study.direct.fit.inputs(x, "cpu")
        active = d.any(1).numpy()
        previous = json.loads(
            (study.root / f"rtm-autoresearch-{number}-direct.json").read_bytes()
        )
        references = previous if number == 1074 else previous["panels"]
        result[condition] = {}
        for name, (all_losses, y, phase, _) in panels.items():
            sl = slice(8192) if name == "pairs" else slice(8192, None)
            known = references[name]["brier"]
            losses = {n: all_losses[n] for n in known}
            assert known == {n: float(v.mean()) for n, v in losses.items()}
            losses.update(
                {
                    n: (np.array(row[condition][name]) - y) ** 2
                    for n, row in doc["outputs"].items()
                }
            )
            result[condition][name] = evaluate(losses, phase, z[sl], active[sl], y, ref)
    return {
        "runs": [1093, 1094],
        "forecasts": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": result,
        "pass": all(d["pass"] for group in result.values() for d in group.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
