"""R5185. Compile the learned no-read policy into selected rows of a relation gate."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_conetransfer as fit
import torch

REG = "8e6447d9e1b0909f7321d3bf304dc05561bd6651"
LOCK = "9ff2a5482bce881b5f57540bccfc625ba5026d9753f892208e64370c129c9b08"
cross = fit.cross
basis = fit.basis
PHASE = (torch.arange(24) % 12) // 4
MASKS = torch.tensor(
    [[(mask >> h) & 1 for h in range(3)] for mask in range(8)], dtype=torch.float64
)


def compile_table(active, base, mask):
    return torch.where(MASKS[mask, PHASE, None, None].bool(), active, base)


def policy(h, a, mode, expanded, reads, old, cert):
    source = "internal" if mode == "off" else mode
    entry = old[source][h]
    control = old["relationOff"][h]
    test = entry["test"]
    assert (
        test == control["test"] == old[mode][h]["test"] == list(range(4 * h, 4 * h + 4))
    )
    assert entry["fit"] == control["fit"] and not set(entry["fit"]) & set(test)

    def table(item):
        return fit.witness.point(cert[item["certificate"]]["point"], 24, 9)

    cuts = torch.tensor(entry["cuts"], dtype=torch.float64)
    active = table(entry)
    base = table(control)[:, 4:5].expand_as(active)
    chosen = compile_table(active, base, 4)
    held = [cross.support.cells(expanded[i], reads[i], cuts) for i in test]
    b, c = [
        torch.stack(v)
        for v in zip(*(cross.fit.ternary.compress(p, 24) for p in held), strict=True)
    ]

    def stages(z):
        x = z.reshape(216, 5)
        g = ((b - (c @ x[..., None]).squeeze(-1)) * x).sum(-1)
        return g.reshape(4, 24, 2, 3, 36).sum((2, 4))

    parent = stages(base)
    delta = stages(active) - parent
    scores = (parent.sum(-1, keepdim=True) + delta @ MASKS.T).permute(2, 0, 1)
    errors = []
    for k, d in [(0, control), (7, old[mode][h])]:
        errors.append(float((scores[k] - b.new_tensor(d["scores"])).abs().max()))
    raw = torch.stack([4 * fit.witness.evaluate([p], chosen) for p in held])
    errors.append(float((scores[4] - raw).abs().max()))
    if mode in ("internal", "off"):
        actual = torch.stack(
            [fit.runtime(expanded[i], a, mode, cuts, chosen, True) for i in test]
        )
        errors.append(float((actual - raw).abs().max()))
    assert max(errors) < 1e-12
    return {
        "test": test,
        "error": max(errors),
        "scores": scores.tolist(),
        "delta": delta.tolist(),
    }


@torch.no_grad()
def report(folder, path):
    assert basis.t.sha(path) == LOCK
    doc = json.loads(path.read_text())
    assert doc["registration"] == fit.REG
    meta, panels, expanded = cross.load(folder)
    assert doc["keys"] == [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    results = {}
    main = np.array([k.endswith("/all") for k in doc["keys"]])
    for a, arm in enumerate(cross.ARMS):
        ref = doc["results"][arm]
        records = {}
        scores = {}
        for mode in cross.MODES:
            reads = fit.trial.signals(
                panels, a, "relationOff" if mode == "off" else mode, True
            )
            group = [
                policy(
                    h,
                    a,
                    mode,
                    expanded,
                    reads,
                    ref["records"]["product"],
                    doc["certificates"],
                )
                for h in range(3)
            ]
            records[mode] = group
            scores[mode] = np.concatenate([rec["scores"] for rec in group], axis=1)
        reports = []
        for i in range(8):
            inputs = {m: x[i] for m, x in scores.items()}
            for key in ("fixed", "odds"):
                inputs[key] = (
                    np.array(ref["product"]["means"][key])
                    .reshape(3, 24)
                    .repeat(4, axis=0)
                )
            inputs["allStages"] = scores["internal"][7]
            reports.append(cross.fit.previous.summarize(inputs, main))
        results[arm] = {"records": records, "masks": reports}
        print(arm, file=sys.stderr, flush=True)
    return {
        "run": 5185,
        "registration": REG,
        "source": LOCK,
        "keys": doc["keys"],
        "primary": 4,
        "masks": MASKS.tolist(),
        "controls": cross.fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--input", type=Path, default=basis.t.path("5184-gate-conetransfer.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder, args.input), sort_keys=True, allow_nan=False))
