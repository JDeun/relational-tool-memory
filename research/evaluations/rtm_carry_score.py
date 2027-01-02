"""R1101/02. Paired recurrent forecasts against the frozen direct and internal controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_aligned_gate as gate
import rtm_carry_forecast as study
import torch

b, root, engine = study.b, study.root, study.engine
digest, direct = study.digest, study.direct
FIRST = "11f50aad9cfcae964e7f01f0f8cc423db9bcedadeb982e9d8a38a4dfe3b42b31"
GATE = "b55297bcd8973587f62e78163685158336f3f4eb7665247e7733702dbd24f1b2"


def load(folder, canonical, key):
    _, shared, _ = study.orientation.direct.verify()
    earlier = b.fresh.read(study.archive(1101))
    assert digest(earlier) == FIRST
    doc = b.fresh.read(study.archive(1102)) if canonical else earlier
    assert digest(doc) == key and doc == study.prepare(folder, canonical)
    previous = b.fresh.read(gate.policy.PATH)
    gates = b.fresh.read(gate.PATH)
    assert digest(previous) == gate.LOCK and digest(gates) == GATE
    for source in (previous, gates):
        shared.update({k: np.array(v) for k, v in source["controls"].items()})
    current = {k: np.array(v) for k, v in doc["predictions"].items()}
    if canonical:
        current.update(
            {"original_" + n: np.asarray(v) for n, v in earlier["predictions"].items()}
        )
    return shared, current, previous, gates


def individual(model, base, canonical, x, previous, gates):
    out = {}
    report = b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    for run in (912, 983, 993) if canonical else (912, 983):
        path = root / f"rtm-autoresearch-{run}-{model}.json.gz"
        summary = json.loads(
            (root / f"rtm-autoresearch-{run}-{model}.json").read_bytes()
        )
        assert b.decoder.sha256_file(path) == summary["sha256"]
        proof = b.fresh.read(path)
        scores, ok, ordinary = engine.validate(proof, model, report, run=run)
        assert ok and ordinary
        if run != 993:
            out[f"internal{run}"] = direct.forecast(x, scores)
        else:
            sign = torch.tensor(proof["orientation"])
            s = torch.from_numpy(scores).reshape(-1, 3)
            mass = torch.from_numpy(x).reshape(-1, 3, 2)
            for mode in ("both", "cause", "outcome"):
                out["canonical_" + mode] = study.orientation.oriented(
                    mass, s, sign, mode
                )
    for source in (previous, gates):
        out.update({k: np.array(v) for k, v in source["models"][model].items()})
    same = out["canonical_cause" if canonical else "internal983"]
    np.testing.assert_allclose(base, same, rtol=0, atol=1e-12)
    return out


def report(folder, canonical=False, key=FIRST):
    shared, current, previous, gates = load(folder, canonical, key)
    _, x, t, y, phase, novel = direct.load()
    np.testing.assert_array_equal(shared["removed"], x[..., 1].sum(-1))
    rows = {}
    for m in study.models:
        controls = shared | individual(
            m, current[m + "_current"], canonical, x, previous, gates
        )
        controls.update(
            {
                k: v
                for k, v in current.items()
                if not any(other in k for other in study.models if other != m)
            }
        )
        primary = controls.pop(m + "_carry")
        extra = {n: ((p - y) ** 2).mean((1, 2)) for n, p in controls.items()}
        result = direct.compare(primary, shared["removed"], y, t, phase, novel, extra)
        for panel in result["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        change = (current[m + "_current"] - y) ** 2 - (primary - y) ** 2
        rows[m] = result | {
            "vsCurrentByPhase": direct.phases.gain_groups(
                (primary - y) ** 2,
                (current[m + "_current"] - y) ** 2,
                t,
                direct.phases.phase_masks(phase),
            ),
            "vsCurrent": change.mean((1, 2)).tolist(),
            "controls": len(extra),
        }
    return {
        "run": 1102 if canonical else 1101,
        "forecasts": key,
        "heldTargets": 24576,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--canonical-digest")
    args = parser.parse_args()
    b.decoder.print_report(
        report(args.folder, bool(args.canonical_digest), args.canonical_digest or FIRST)
    )
