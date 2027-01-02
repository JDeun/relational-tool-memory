"""R799. Paired first-encounter prompts with exactly reversed option positions."""

import argparse
from pathlib import Path

import numpy as np
import rtm_notice_internal as gate
import torch

lm, infer = gate.lm, gate.lm.infer


def paired(model, file):
    forward = gate.readouts(model)
    rows = infer.first_only(infer.inputs())
    proof = infer.fresh.read(file)
    ref = infer.fresh.read(gate.ROOT / f"rtm-autoresearch-791-{model}.json.gz")
    assert all(proof[k] == ref[k] for k in ("model", "bridge", "report", "public", "basis"))
    assert len(rows) == 384 and lm.digest(rows) == proof["input"]
    assert proof["prompts"] == lm.digest([infer.prompt(c, n, True) for c, n, _ in rows])
    ordinary = proof["ordinary"].values()
    assert sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
    reversed_odds = [np.asarray(proof[k]).reshape(3, 32, 2, 2, 17)[..., 0] for k in ("on", "off")]
    assert all(np.isfinite(v).all() for v in reversed_odds)
    return [(a - c) / 2 for a, c in zip(forward, reversed_odds, strict=True)]


def audit(sources, files):
    paths = {infer.fresh.read(f)["model"]: f for f in files}
    assert sorted(paths) == sorted(infer.MODELS)
    result = gate.audit(sources, lambda model: paired(model, paths[model]), 799)
    result["proofs"] = {m: infer.hidden.sha256_file(f) for m, f in paths.items()}
    result["reversedPerModel"] = 384
    result["ordinaryPreserved"] = True
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs=2, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    lm.b.decoder.print_report(audit(list(gate.trial.cue.symmetric.cohorts()), args.files))
