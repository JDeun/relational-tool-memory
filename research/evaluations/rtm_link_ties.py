"""R1172. Identify all near-optimal one-bit assignments and their held ambiguity."""

import numpy as np
import rtm_link_score as score
import torch

study, test = score.study, score.test


def report():
    _, rows = score.controls()
    meta = rows["codebook"]["fit"]
    loss = np.asarray(meta["loss"])
    codes = np.flatnonzero(loss <= loss.min() + 1e-12)
    assert len(loss) == 2048 and meta["chosen"] in codes
    doc = study.source()
    train = doc["train"]
    cost = study.fit.Assignment(train["category"], train["twin"], "cpu")
    bins = [study.swap.encode(np.asarray(doc[k]["log"])) for k in ("train", "held")]
    base, _, _ = study.swap.inputs()
    history = test.b.fresh.read(study.swap.audit.study.archive(None))
    assert test.digest(history) == study.swap.audit.stream.DIRECT
    groups = {}
    for code in codes.tolist():
        bits = (code >> np.arange(12)) & 1
        tr, te = (bits[z] for z in bins)
        t = tr ^ tr[0]
        held = te ^ tr[0]
        key = (t.tobytes(), held.tobytes())
        if key not in groups:
            row = study.decode(t, held, {}, cost, base, history)
            assert abs(loss[code] - row["hardLoss"]) < 1e-12
            hit = score.hit(row["blocks"], "own")
            groups[key] = {
                "codes": [],
                "scores": hit.mean(0).tolist(),
                "byOrder": hit.tolist(),
            }
        groups[key]["codes"].append(code)
        if code == meta["chosen"]:
            np.testing.assert_array_equal(
                groups[key]["byOrder"], score.hit(rows["codebook"]["blocks"], "own")
            )
    stats = []
    for key in dict.fromkeys(k[0] for k in groups):
        matching = [v for k, v in groups.items() if k[0] == key]
        scores = np.array([v["scores"] for v in matching])
        stats.append(
            {
                "projections": matching,
                "count": len(matching),
                "min": scores.min(0).tolist(),
                "max": scores.max(0).tolist(),
                "span": np.ptp(scores, axis=0).tolist(),
            }
        )
    return {
        "run": 1172,
        "forecasts": score.LOCK,
        "newTargets": 0,
        "panels": ["pairs", "mixed"],
        "binCounts": [np.bincount(z, minlength=12).tolist() for z in bins],
        "bestLoss": float(loss.min()),
        "ties": len(codes),
        "trainPartitions": len(stats),
        "jointPartitions": len(groups),
        "partitions": stats,
        "withinOnePoint": all(max(v["span"]) <= 0.01 for v in stats),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    test.b.decoder.print_report(report())
