"""R5285. Replace Qwen R4476 by Gemma R4476 while preserving both R4388 controls."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer_score as base
import rtm_carry_online_budget_routed_transfer as transfer
import torch

f = base.f
REG = "374bc69b5bf649bccc6198cb73ee56cbae16d26c"
ARMS = (*base.ARMS[:2], "Gemma4476")
PREVIOUS = f.ROOT / "rtm-autoresearch-5278-binding-transfer.json"
LOCK = "baac97957ff0264b4e3b847b48d00f6e33e08b3c801e95b542de13b14f853ae2"


def replace(doc, qwen, gemma):
    # Preserve Qwen's matched direct computation, and both R4388 channels.
    assert qwen[:, 1, :, 0].shape == gemma.shape and np.isfinite(gemma).all()
    reads = qwen.copy()
    signals = doc["signals"].copy()
    reads[:, 1, :, 0] = gemma
    signals[2, :, 0] = gemma[0]
    return {**doc, "signals": signals}, reads


def original(i, doc, labels, values):
    # The original-policy comparator must also use the new Gemma signals.
    y, _ = labels
    prob, _ = f.inputs(i, doc)
    weights = f.coefficients(i)
    out = {}
    with patch.multiple(
        f, LEARNED=("internal",), METHODS=("internal", "first", "F", "odds")
    ):
        for t, clock in enumerate(f.SCHEDULES):
            one = doc["one"][t]
            error = y[:, None] - one
            gain = np.zeros_like(one)
            for k, changes in enumerate(f.changes(doc, t, prob[t], values, weights)):
                delta = changes[2, 0]
                gain += delta * (2 * error - delta) / 5
            assert k == 4
            total = (gain * doc["prob"][t, ..., None]).sum(1)
            for e, env in enumerate(base.prior.ENVS):
                out[f"{env}/{clock}/all"] = float(total[e * 128 : e * 128 + 128].mean())
    return out


def check(old, stats, data):
    reference = np.asarray(old["jack"])
    assert data.shape == reference.shape == (4, 2, 128, 2, 3, 7)
    np.testing.assert_allclose(
        data[..., :2, :], reference[..., :2, :], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        data[..., 2, [1, 4, 6]], reference[..., 2, [1, 4, 6]], atol=1e-12, rtol=0
    )
    for key, row in stats["results"].items():
        for j, name in enumerate(ARMS):
            for metric, v in row[name].items():
                if j < 2 or metric.startswith("direct"):
                    prev = old["results"][key][base.ARMS[j]][metric]["estimate"]
                    assert abs(v["estimate"] - prev) < 1e-12


def report():
    assert f.pred.sha(PREVIOUS) == LOCK
    old = json.loads(PREVIOUS.read_text())
    assert old["primary"] == f.pred.sha(base.PRIMARY)
    ref = json.loads(base.PRIMARY.read_text())
    src = base.trial
    entries, key, docs = src.seal.load()
    assert old["seal"] == ref["seal"] == key
    with src.trial_context():
        head, files, labels = src.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    g1, m1 = base.transfer.verify()
    g2, m2 = transfer.verify()
    assert old["gemma"] == m1["sha256"] and old["qwen"] == f.pred.sha(
        base.transfer.QWEN
    )
    assert m1["revision"] == m2["revision"]
    guards, rows, scores = [], [], []
    with np.load(base.transfer.QWEN) as reads:
        for i, (doc, lab) in enumerate(zip(docs, labels, strict=True)):
            q = base.transfer.validate_qwen(i, reads)
            new, r = replace(doc, q, g2[i])
            values = f.duration.verify(i)
            scores.append(original(i, new, lab, values))
            guard, terms = base.panel(i, new, lab, values, r, g1[i])
            guards.append(guard)
            rows.append(terms)
            print(i, file=sys.stderr, flush=True)
    data = np.stack(rows)
    comparator = {k: float(np.mean([rec[k] for rec in scores])) for k in scores[0]}
    for k, v in comparator.items():
        ref["means"][k]["means"][2][ref["methods"].index("internal")] = v
    with patch.object(base, "ARMS", ARMS):
        stats = base.summary(guards, data, ref)
    check(old, stats, data)
    stats["transfer"] = (
        old["decisions"]["Qwen4476"]["pass"] and stats["decisions"]["Gemma4476"]["pass"]
    )
    return {
        "run": 5285,
        "exploratory": True,
        "registration": REG,
        "parent": LOCK,
        "input": f.pred.sha(transfer.INPUT),
        "gemma": m2,
        "arms": ARMS,
        "seeds": base.SEEDS,
        "draws": base.DRAWS,
        "metrics": base.prior.METRICS,
        "originalGemma4476": comparator,
        "panels": guards,
        "jack": data.tolist(),
        **stats,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
