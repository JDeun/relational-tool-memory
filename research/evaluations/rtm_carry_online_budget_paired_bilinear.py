"""R5286. Match the weights and the correction policy, replace only the read."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_paired_anchor as anchor
import torch

REG = "b2b4e659f70312461b258a5dbdea94c67ec3cb1f"
LOCK = "c5b43d4a20787a18dec6d4dea645b5923f80192ddcb26be2647b5899e81721eb"
SEEDS = (528601, 528602)
risk = anchor.risk
f = anchor.f
NAMES = tuple("bilinear" if k == "direct" else k for k in anchor.NAMES)


def bilinear(x, w, h):
    a, b = x[..., 0, :] @ w[0], x[..., 1, :] @ w[1]
    return np.einsum("...i,kij,...j->...k", a, h, b)[..., f.pred.dual.SLOTS]


def inputs():
    locks = f.pred.locks()
    with np.load(f.pred.dual.fit.base.rank.PATH) as rank:
        h = rank["h"] / rank["scale"]
    tables = {}
    with np.load(risk.transfer.QWEN) as archive:
        for i in range(4):
            x = archive[f"writes{i}"]
            for j in range(2):
                ys = []
                for k, seed in enumerate(f.pred.dual.train.SEEDS):
                    path = f.pred.MODELS[j].output(seed)
                    assert f.pred.sha(path) == locks[j, k]
                    with np.load(path) as d:
                        ys.append(bilinear(x, d["w_internal"], h))
                tables[i, j] = np.stack(ys, axis=1)
    return tables


def compare(ref, out):
    exact = [i for i, m in enumerate(NAMES) if m != "bilinear"]
    for k, r in out["means"].items():
        np.testing.assert_allclose(
            np.array(r)[:, exact],
            np.array(ref["means"][k])[:, exact],
            atol=1e-12,
            rtol=0,
        )
    keep = [i - 1 for i in exact if i > 0]
    np.testing.assert_allclose(
        np.asarray(out["jack"])[..., keep],
        np.asarray(ref["jack"])[..., keep],
        atol=1e-12,
        rtol=0,
    )


def report():
    path = f.ROOT / "rtm-autoresearch-5282-paired-anchor.json"
    assert f.pred.sha(path) == LOCK
    previous = json.loads(path.read_text())
    tables = inputs()
    old = risk.residual.proposals
    build = anchor.forecasts
    panel = -1
    current = None
    audit = [
        {
            "n": 0,
            "absolute": 0.0,
            "max": 0.0,
            "initialMax": 0.0,
            "changed": 0,
            "size": 0,
        }
        for _ in range(2)
    ]

    def replace(doc, t, prob, values, weights, reads, j):
        nonlocal panel, current
        if not t and not j:
            panel += 1
        current = j
        a = risk.repair.MODELS[j]
        z = tables[panel, j]
        record = audit[j]
        slot = f.fit.data.METHODS.index("linearized")
        err = float(np.max(abs(z[0] - doc["signals"][a, :, slot])))
        assert err <= 1e-10
        record["initialMax"] = max(err, record["initialMax"])
        if not t:
            d = abs(z - reads[:, j, :, 0])
            record["absolute"] += float(d.sum())
            record["max"] = max(record["max"], float(d.max()))
            record["n"] += d.size
        # Use the direct column as a temporary input for the linearized read.
        # The anchor, riskDirect and internal forecasts remain untouched.
        target = reads.copy()
        target[:, j, :, 1] = z
        signals = doc["signals"].copy()
        signals[a, :, 1] = z[0]
        _, cuts, logits = weights[a, "internal"]
        matched = {**weights, (a, "direct"): ("direct", cuts, logits)}
        yield from old({**doc, "signals": signals}, t, prob, values, matched, target, j)

    def track(stack, raw):
        result = build(stack, raw)
        d = abs(result[0, 0] - result[0, 2])
        audit[current]["changed"] += int((d > 1e-12).sum())
        audit[current]["size"] += d.size
        return result

    with (
        patch.object(risk.residual, "proposals", replace),
        patch.multiple(anchor, forecasts=track, SEEDS=SEEDS, NAMES=NAMES),
    ):
        out = anchor.report()
    assert panel == 3
    compare(previous, out)
    for record in audit:
        assert record["size"] == 4 * 2 * 5 * 256 * 9 * 64
        record["mean"] = record["absolute"] / record["n"]
        record["fraction"] = record["changed"] / record["size"]
    out.update(run=5286, registration=REG, anchor=LOCK, audit=audit)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
