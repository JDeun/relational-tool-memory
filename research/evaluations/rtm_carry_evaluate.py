"""R1104/05. Separate effects of training horizon and memory persistence."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_direct as study
import rtm_carry_score as previous
import torch

b, digest, root = study.b, study.digest, study.root
replay = study.replay
LOCK = "3927de7a9d0683a8b85073ee5fdfaaca5019c38e6c30615be5408ba1a8d15a7b"
INTERNAL = root / "rtm-autoresearch-1105-forecasts.json.gz"


def internal(folder, proofs):
    data, facts, x = study.inputs()
    signals, meta = {}, {}
    for m in replay.models:
        path = proofs / f"r1105-{m}.json.gz"
        raw = b.fresh.read(path)
        report = b.fresh.read(root / f"rtm-autoresearch-903-{m}.json.gz")["report"]
        scores, valid, preserved = replay.engine.validate(raw, m, report, run=1105)
        assert not scores[:, :, 0].any()
        signals["sequence_" + m] = scores
        meta[m] = {
            "sha256": b.decoder.sha256_file(path),
            "valid": valid,
            "ordinary": preserved,
            **{
                k: raw[k]
                for k in (
                    "intervals",
                    "checks",
                    "readSeconds",
                    "trainSeconds",
                    "peakBytes",
                )
            },
        }
    values, checks = replay.replay(folder, data, facts, signals, x, signals)
    return {
        "run": 1105,
        "controls": LOCK,
        "proofs": meta,
        "afterRevocation": checks,
        "predictions": {n: v.tolist() for n, v in values.items()},
    }


def report(folder, proofs=None, key=None):
    old, carry, previous_policy, gates = previous.load(folder, False, previous.FIRST)
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == LOCK and doc == study.prepare(folder)
    predictions = {n: np.asarray(v) for n, v in doc["predictions"].items()}
    assert len(predictions) == 20 and not set(predictions) & (old.keys() | carry.keys())
    shared = (
        old
        | {n: v for n, v in carry.items() if not any(m in n for m in replay.models)}
        | predictions
    )
    if proofs:
        record = b.fresh.read(INTERNAL)
        assert key and digest(record) == key and record == internal(folder, proofs)
    _, x, t, y, phase, novel = previous.direct.load()

    def compare(controls, primary):
        p = controls[primary]
        alternatives = {
            k: ((v - y) ** 2).mean((1, 2)) for k, v in controls.items() if k != primary
        }
        z = previous.direct.compare(
            p, shared["removed"], y, t, phase, novel, alternatives
        )
        for panel in z["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        return z | {"controls": len(alternatives)}

    info = {"forecasts": LOCK, "heldTargets": 24576, "newTargets": 0}
    if proofs is None:
        rows = {k: compare(shared, k) for k in predictions if k.endswith("_carry")}
        return info | {"run": 1104, "direct": rows, "pass": rows[study.PRIMARY]["pass"]}
    rows = {}
    for m in replay.models:
        controls = shared | previous.individual(
            m, carry[m + "_current"], False, x, previous_policy, gates
        )
        controls.update({k: v for k, v in carry.items() if m in k})
        controls.update(
            {k: np.asarray(v) for k, v in record["predictions"].items() if m in k}
        )
        result = compare(controls, "sequence_" + m + "_carry")
        meta = record["proofs"][m]
        rows[m] = result | meta | {"pass": result["pass"] and meta["valid"]}
    return info | {
        "run": 1105,
        "internal": key,
        "models": rows,
        "pass": all(v["pass"] for v in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--proofs", type=Path)
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--digest")
    args = parser.parse_args()
    if args.lock:
        assert args.proofs and not INTERNAL.exists()
        doc = internal(args.folder, args.proofs)
        b.fresh.write(INTERNAL, doc)
        print(digest(doc))
    else:
        assert bool(args.proofs) == bool(args.digest)
        b.decoder.print_report(report(args.folder, args.proofs, args.digest))
