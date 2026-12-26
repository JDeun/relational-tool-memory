"""R1155. Evaluate the contribution of the learned orientation prior."""

import argparse
import json

import numpy as np
import rtm_age_history_audit_score as replay
import rtm_age_history_sign as sign
import torch

audit, test = sign.audit, sign.test
study = audit.study
LOCK = "1609e3f9f8823211ef1b6585e55ef147eed89130e4c7b2dd508c51c091d84daf"


def measure(row, metrics):
    out = {}
    for name, v in row.items():
        p = np.asarray(v["prob"])
        hit = np.diag(np.asarray(v["choices"])[1:])
        intact = p[0] ** 2
        failed = ((1 - p[1:]) ** 2).mean()
        out[name] = {
            "detection": (intact + failed) / 2,
            "falseCost": intact,
            "missCost": failed,
            "hit": hit.mean(),
        }
        for k, g in metrics.items():
            if k.startswith("gain_") or k == "rate":
                out[name][k] = (hit[:, None] * g).mean()
    return out


def summarize(rows, ref):
    assert len(rows) == 64
    stats = {
        k: {n: float(np.mean([r[k][n] for r in rows])) for n in v}
        for k, v in rows[0].items()
    }
    for n, r in (("path", "likely"), ("uniform", "uniform")):
        expected = ref["policies"][r]
        for k, v in stats[n].items():
            if k == "hit":
                assert abs(v - expected["hit"]) < 1e-12
            elif k in expected:
                assert abs(v - expected[k]["mean"]) < 1e-12
    main = stats["combined"]
    detect = main["hit"] - stats["uniform"]["hit"] >= 0.05 and all(
        main["hit"] > v["hit"] for k, v in stats.items() if k != "combined"
    )
    accurate = all(
        v > max(0.0, stats["uniform"][k])
        for k, v in main.items()
        if k.startswith("gain_")
    )
    return {"detectionPass": detect, "accuracyPass": accurate, "policies": stats}


def report(model):
    doc = test.b.fresh.read(sign.PATH)
    assert test.digest(doc) == LOCK and doc == sign.prepare()
    plans = test.b.fresh.read(study.archive(None))
    assert test.digest(plans) == doc["source"]
    ref = json.loads((test.root / f"rtm-autoresearch-1150-{model}.json").read_bytes())
    key, _, _, internal = study.source(model)
    assert key == ref["source"]
    params = study.source(None)[3] | internal
    inp = test.data.score.controls()
    y = np.concatenate([inp[k][1].ravel() for k in ("pairs", "mixed")])
    entries = {"pairs": [], "mixed": []}
    for row, (_, _, w, x, later, idx) in zip(
        doc["rows"], audit.blocks(plans), strict=True
    ):
        rates = replay.history(w, x, later)
        k, metrics, _ = replay.block(params, y, idx, rates)
        entries[k].append(measure(row, metrics))
    tables = {k: summarize(v, ref[k]) for k, v in entries.items()}
    return {
        "run": 1155,
        "heldTargets": 12288,
        "newTargets": 0,
        "model": model,
        "source": key,
        "choices": LOCK,
        "pass": all(v["accuracyPass"] and v["detectionPass"] for v in tables.values()),
        **tables,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    test.b.decoder.print_report(report(parser.parse_args().model))
