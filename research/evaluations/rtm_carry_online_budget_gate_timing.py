"""R5160. Attribute frozen policy differences to observation time and confidence."""

import json
import sys

import rtm_carry_online_budget_gate_confidence as confidence
import torch

REG = "0f8e6875eb7e03f631e66c943782fe69747f5143"
LOCK = "f90580a6e35a3021e442bd12aba07b238f36ec2753fed739d8e36c16cd98b62c"
basis = confidence.basis
FAULT = "R4540/shifted/fourth/fault"
MODES = ("internal", "direct", "off", "odds")


def decompose(panel, a, mode, layer, weight):
    common, idx, read, group, b, c = panel
    r, k = group.T
    z = common[:, 5]
    phase = (common[:, 2] + common[:, 3]).long()
    band = (z > -0.5).long() + (z >= 0).long() + (z >= 0.5).long()
    assert ((band == 0) | (band == 3)).equal(
        confidence.ConfidencePhaseTrust.state(common) >= 12
    )
    if mode == "odds":
        row = b[:, -1] - c[:, -1, -1]
    else:
        cuts = torch.tensor(weight["cuts"], dtype=b.dtype)
        gate = layer(cuts[:, 0])
        gate.logits.copy_(torch.tensor(weight["logits"], dtype=b.dtype))
        m = basis.MODES.index("relationOff" if mode == "off" else mode)
        outputs = []
        for j in range(5):
            gate.thresholds.copy_(cuts[:, j])
            first, now = [read[a, j, m, ix] for ix in idx.T]
            outputs.append(gate.probabilities(common, first, now)[r, 1:])
        row = -basis.archive.fit.losses(torch.stack(outputs, 1), b[:, 1:], c[:, 1:, 1:])
    code = k * 12 + phase[r] * 4 + band[r]
    return b.new_zeros(24 * 12).index_add_(0, code, row).reshape(24, 3, 4)


def breakdown(x):
    m = x * 1e6
    return {
        "phaseBand": m.tolist(),
        "total": float(m.sum()),
        "before": float(m[:2].sum()),
        "after": float(m[2].sum()),
        "tails": float(m[:, [0, 3]].sum()),
        "middle": float(m[:, 1:3].sum()),
    }


@torch.no_grad()
def report():
    sources = []
    for path, lock in (
        ("5156-gate-ternaryfit.json", confidence.LOCK),
        ("5159-gate-confidence.json", LOCK),
    ):
        p = basis.t.path(path)
        assert basis.t.sha(p) == lock
        sources.append(json.loads(p.read_text()))
    meta, panels = confidence.fit.ternary.load()
    keys = sources[0]["keys"]
    assert (
        keys
        == sources[1]["keys"]
        == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    )
    mask = torch.tensor([k.endswith("/all") for k in keys])
    assert mask.sum() == 12
    results = {}
    for a, arm in enumerate(basis.ARMS):
        raw = {}
        errors = []
        for ref, layer in zip(
            sources,
            (confidence.fit.ternary.Gate, confidence.ConfidencePhaseTrust),
            strict=True,
        ):
            entry = ref["results"][arm]
            assert (
                keys[entry["means"]["internal"].index(min(entry["means"]["internal"]))]
                == FAULT
            )
            for mode in MODES:
                source = "internal" if mode == "off" else mode
                items = []
                for i, panel in enumerate(panels):
                    w = None if mode == "odds" else entry["weights"][source][i // 4]
                    if w is not None:
                        assert i in w["held"] and i not in w["train"]
                    items.append(decompose(panel, a, mode, layer, w))
                x = torch.stack(items)
                agg = x.reshape(3, 4, 24, 3, 4).mean(1).reshape(72, 3, 4)
                for key, v in (("panels", x), ("means", agg)):
                    original = torch.tensor(entry[key][mode], dtype=x.dtype)
                    errors.append(float((original - v.sum((-2, -1))).abs().max()))
                raw[f"{ref['run']}/{mode}"] = agg
        assert max(errors) < 1e-12
        assert torch.equal(raw["5156/odds"], raw["5159/odds"])
        diffs = {"extraLoss": raw["5156/internal"] - raw["5159/internal"]}
        for run in (5156, 5159):
            for mode in MODES[1:]:
                diffs[f"{run}/vs/{mode}"] = (
                    raw[f"{run}/internal"] - raw[f"{run}/{mode}"]
                )
        summary = {
            k: {
                "fault": breakdown(v[keys.index(FAULT)]),
                "all": breakdown(v[mask].mean(0)),
            }
            for k, v in diffs.items()
        }
        results[arm] = {
            "summary": summary,
            "error": max(errors),
            "rows": {k: v.tolist() for k, v in raw.items()},
        }
        print(arm, summary["extraLoss"]["fault"], file=sys.stderr, flush=True)
    return {
        "run": 5160,
        "registration": REG,
        "sources": [confidence.LOCK, LOCK],
        "keys": keys,
        "fault": FAULT,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
