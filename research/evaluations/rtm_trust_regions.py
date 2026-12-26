"""Evidence regions on paired retrieval paths. Keep both variants in the same bootstrap block."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_misbound_experience as mis
import rtm_retrieval_trial as retrieval
import torch

from rtm_model.revision_evidence import digest

b, trial = retrieval.b, retrieval.trial
commitment = Path("research/results/rtm-autoresearch-749-regions-commitment.json")


def paths(data):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    records = []
    for run in b.RETRIEVAL:
        trial.select_fixture(run)
        scopes = data["groups"][str(run)]
        priors = {(s["split"], s["group"]): retrieval.histories(weights, s, None) for s in scopes}
        for s in scopes:
            split, g = s["split"], s["group"]
            source, inputs, _ = retrieval.rel.checks.causes.primary(weights, s, blind=True)
            ledger = {i: retrieval.rel.checks.read(source, i, "degraded") for i in retrieval.rel.schedule(inputs)}
            index = len(records) * 64
            cases = data["cases"][index : index + 64]
            pair = []
            for prefix, first in (("original_", priors[split, g][0]), ("swapped_", priors[split, (g + 3) % 8][1])):
                trace = mis.replay(first, weights.prior, inputs[2], ledger, trust=0.5)
                direct = [[c["direct"][prefix + k] for k in ("given", "ignore", "half")] for c in cases]
                torch.testing.assert_close(trace[:, :3], first.new_tensor(direct), atol=1e-11, rtol=0)
                pair.append(trace[:, [0, 1, 2, 4]].tolist())
            records.append(pair)
    assert len(records) == 32
    return records


def seal(data, records):
    return {
        "run": 749,
        "cases": 2048,
        "data": digest(data),
        "probabilities": digest(records),
        "thresholds": [0.2, 0.8],
    }


def audit(archive, records):
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    assert seal(data, records) == json.loads(commitment.read_bytes())
    labels = []
    for run in b.RETRIEVAL:
        trial.select_fixture(run)
        for s in data["groups"][str(run)]:
            meta = s["meta"]
            packets = archive["outcomes"][meta["name"]]
            labels.append(
                [
                    trial.verified_outcome(meta, row, p, archive["seal"], s["split"])
                    for row, p in zip(s["rows"], packets, strict=True)
                ]
            )
    rows = np.asarray(records)
    assert rows.shape == (32, 2, 64, 4)
    p = rows[:, :, :, 3]
    loss = (rows[:, :, :, :3] - np.array(labels)[:, None, :, None]) ** 2
    idx = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(74901).integers(0, 2, (10000, 2, 2, 8))
    sample = idx[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    table = {}
    for key, mask in (("ignore", p < 0.2), ("hold", (p >= 0.2) & (p <= 0.8)), ("trust", p > 0.8)):
        counts = mask.sum((1, 2))
        if not counts.sum():
            table[key] = {"paths": 0, "supportsDecision": False}
            continue
        total = counts[sample].sum(-1)
        delta = loss[:, :, :, 1] - loss[:, :, :, 0]
        if key == "ignore":
            delta = -delta
        block = (delta * mask).sum((1, 2))
        valid = total > 0
        ci = np.quantile(block[sample].sum(-1)[valid] / total[valid], [0.025, 0.975]).tolist()
        gain = float(delta[mask].mean())
        table[key] = {
            "paths": int(mask.sum()),
            "scopes": int((counts > 0).sum()),
            "fractionOriginal": float(mask[:, 0].sum() / mask.sum()),
            "brier": dict(zip(("given", "ignore", "continuous"), loss[mask].mean(0).tolist(), strict=True)),
            "gainOfUseExceptIgnore": gain,
            "interval": ci,
            "emptyDraws": int((~valid).sum()),
            "supportsDecision": bool(
                key != "hold" and mask.sum() >= 128 and (counts > 0).sum() >= 8 and gain >= 0.002 and ci[0] > 0
            ),
        }
    ignored = np.maximum.accumulate(p < 0.2, axis=-1)
    returned = (ignored & (p > 0.8)).any(-1)
    return {
        "run": 749,
        "seal": archive["seal"],
        "regions": table,
        "supported": all(table[k]["supportsDecision"] for k in ("ignore", "trust")),
        "everIgnored": ignored.any(-1).sum(0).tolist(),
        "laterTrusted": returned.sum(0).tolist(),
        "order": ["original", "swapped"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("seal", "audit"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = b.fresh.read(args.file)
    if args.mode == "seal":
        result = seal(source, paths(source))
    else:
        result = audit(source, paths(source["sealed"]["data"]))
    b.decoder.print_report(result)
