"""R1600. Require three completed LM reads before opening any outcome."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_utility_score as score
import torch

study, b, direct = score.study, score.b, score.direct
root, timing = study.blocks.study.root, study.timing
MODELS = tuple(timing.replay.models)
PATH = root / "rtm-autoresearch-1600-forecasts.json.gz"


def prepare(folder):
    paths = {m: folder / f"r1600-{m}.json.gz" for m in MODELS}
    assert len(paths) == 3 and all(p.is_file() for p in paths.values())
    data, x = timing.read()
    signals, meta = {}, {}
    for m, path in paths.items():
        proof = b.fresh.read(path)
        ref = b.fresh.read(root / f"rtm-autoresearch-903-{m}.json.gz")["report"]
        z, valid, ordinary = timing.engine.validate(proof, m, ref, run=1600)
        assert (
            valid
            and ordinary
            and all(
                0 < proof[k] < np.inf
                for k in ("trainSeconds", "readSeconds", "peakBytes")
            )
        )
        signals[m] = z
        meta[m] = {
            "sha256": b.decoder.sha256_file(path),
            "valid": valid,
            "ordinary": ordinary,
            **{
                k: proof[k]
                for k in ("trainSeconds", "readSeconds", "peakBytes", "checks")
            },
        }
    return {
        "run": 1600,
        "inputs": timing.TRAIN,
        "blocks": study.train.BLOCKS,
        "proofs": meta,
        "models": study.forecast(folder, data, x, signals),
    }


def controls(model, old, models, y, base):
    panels = [old["models"][model]["panels"][k] for k in direct.phases.IDS]
    keys = set(panels[0]["margins"]) - {"best908"}
    assert len(keys) == 224 and len(models) == 8
    extra = {
        k: np.array([r["brier"] + r["margins"][k] for r in panels])
        for k in sorted(keys)
    }
    extra["r1595"] = np.array([r["brier"] for r in panels])
    for k, v in models.items():
        extra["r1598_" + k] = ((np.asarray(v["tool"]) - y) ** 2).mean((1, 2))
    np.testing.assert_allclose(
        extra["shape_prior_timing"], ((base - y) ** 2).mean((1, 2)), atol=1e-12, rtol=0
    )
    assert len(extra) == 233
    return extra


def report(doc):
    assert set(doc["models"]) == set(doc["proofs"]) == set(MODELS)
    assert all(proof["valid"] and proof["ordinary"] for proof in doc["proofs"].values())
    ref = b.fresh.read(study.PATH)
    assert timing.digest(ref) == score.LOCK
    path = root / "rtm-autoresearch-1595-activity.json"
    assert b.decoder.sha256_file(path) == score.diagnostic.LOCK
    old = json.loads(path.read_bytes())
    _, values, zero = score.reference()
    _, x, t, y, phase, novel = direct.load()
    base = values[..., 0]
    draws = score.paired.draws()
    rows = {}
    for m, v in doc["models"].items():
        q = np.asarray(v["activity"])
        p = np.asarray(v["tool"])
        np.testing.assert_allclose(
            values[..., 1] + q * (values[..., 4] - values[..., 1]),
            p,
            atol=1e-12,
            rtol=0,
        )
        extra = controls(m, old, ref["models"], y, base)
        row = direct.compare(
            p, base, y, t, phase, novel, extra, original=x[..., 1].sum(-1)
        )
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        gain = score.gains(
            zero,
            q,
            y,
            np.isin(phase, [1, 2]).astype(float),
            values[..., 1],
            values[..., 4],
        )
        diff = (np.asarray(ref["models"][study.PRIMARY]["tool"]) - y) ** 2 - (
            p - y
        ) ** 2
        masks = {
            "all": np.ones_like(y, dtype=bool),
            "stable": phase == 0,
            "change": phase == 1,
            "fault": phase == 2,
            "returned": phase >= 3,
        }
        row["paired"] = {
            k: {s: score.paired.estimate(a, draws, mask) for s, mask in masks.items()}
            for k, a in {
                "removed": gain["tool"],
                "matchedDirect": diff,
                "weighted": gain["weighted"],
            }.items()
        }
        rows[m] = row | {"controls": len(extra)}
    return {
        "run": 1600,
        "forecasts": timing.digest(doc),
        "proofs": doc["proofs"],
        "heldTargets": y.size,
        "newTargets": 0,
        "direct": score.LOCK,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--score", help="Content digest of the previously frozen three-model forecasts"
    )
    args = parser.parse_args()
    doc = prepare(args.folder)
    if args.score is None:
        assert not PATH.exists()
        b.fresh.write(PATH, doc)
        assert b.fresh.read(PATH) == doc
        print(timing.digest(doc))
    else:
        assert args.score == timing.digest(doc) and b.fresh.read(PATH) == doc
        b.decoder.print_report(report(doc))
