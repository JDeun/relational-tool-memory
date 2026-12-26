"""Replay both R5170 selection policies through the actual PyTorch gate."""

import argparse
import json
import sys
from pathlib import Path

import rtm_carry_online_budget_gate_crossfit as cross
import torch

from research.runtime.rtm_validated_phase_trust import ValidatedPhaseTrust

LOCK = "2c76a0b9e221ab33f040c1ebcb5cfc302c615df03d4a04dc1c154986c001f9e1"


def decode(doc, record):
    x = cross.witness.point(doc["solutions"][record["solution"]]["point"], 24, 9)
    logits = cross.transfer.probabilities(x)
    cuts = torch.tensor(record["cuts"], dtype=x.dtype)
    return logits, cuts


def score(panel, a, mode, logits, cuts, weights):
    common, ix, read, group, b, c = panel
    m = cross.basis.MODES.index("relationOff" if mode == "off" else mode)
    gate = ValidatedPhaseTrust(cuts[:, 0], weights.reshape(24, 9))
    gate.logits.copy_(logits)
    r, k = group.T
    prob = []
    for j in range(5):
        gate.thresholds.copy_(cuts[:, j])
        first, last = [read[a, j, m, i] for i in ix.T]
        p = gate.probabilities(common, first, last)
        assert p.min() >= 0 and float((p.sum(-1) - 1).abs().max()) < 1e-12
        prob.append(p[r, 1:])
    loss = cross.basis.archive.fit.losses(torch.stack(prob, 1), b[:, 1:], c[:, 1:, 1:])
    return b.new_zeros(24).index_add_(0, k, -loss)


@torch.no_grad()
def verify(folder, doc):
    assert doc["registration"] == cross.REG and doc["source"] == cross.LOCK
    meta, _, expanded = cross.load(folder)
    assert doc["keys"] == [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    results = {}
    for a, arm in enumerate(cross.ARMS):
        rec = doc["results"][arm]
        for mode in cross.MODES:
            source = "internal" if mode == "off" else mode
            errors = []
            for i, record in enumerate(rec["records"][source]):
                h, side = divmod(i, 2)
                train, valid, test = cross.split(h, side)
                assert (
                    record["train"] == train
                    and record["validation"] == valid
                    and record["test"] == test
                )
                assert set(test).isdisjoint({j for g in train + valid for j in g})
                logits, cuts = decode(doc, record)
                for name in cross.SPLITS:
                    weights = torch.tensor(record["groups"][name]) == 3
                    values = torch.stack(
                        [
                            score(expanded[j], a, mode, logits, cuts, weights)
                            for j in test
                        ]
                    )
                    prev = rec["records"][mode][i]["scores"][name]
                    errors.append(float((values - values.new_tensor(prev)).abs().max()))
            assert len(errors) == 12 and max(errors) < 1e-12
            results[f"{arm}/{mode}"] = {
                "checks": len(errors) * 4 * 24,
                "maxError": max(errors),
            }
            print(arm, mode, max(errors), file=sys.stderr, flush=True)
    return {"source": LOCK, "registration": cross.REG, "results": results}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument(
        "--input", default=cross.basis.t.path("5170-gate-crossfit.json"), type=Path
    )
    args = p.parse_args()
    assert cross.basis.t.sha(args.input) == LOCK
    torch.set_num_threads(1)
    print(
        json.dumps(
            verify(args.folder, json.loads(args.input.read_text())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
