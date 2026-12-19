"""R1499–1500. Change only training costs, doubling excess loss over delegation."""

import argparse
from pathlib import Path

import rtm_trust_receipt_joint_write as joint
import torch

gate, old, b, digest = joint.gate, joint.old, joint.b, joint.digest
PATH = gate.scope.plan.trial.root / "rtm-autoresearch-1500-conservative.json.gz"
LOCK = "09a92c3e1ccedf2637f532d6d425ae91ce98c7a031a21bebc38e6449591e4d73"


def conservative(costs):
    assert costs.ndim == 2 and costs.shape[1] == 3
    assert torch.isfinite(costs).all() and costs.min() >= 0 and costs.max() <= 1
    return costs + (costs - costs[:, 2:]).clamp_min(0)


def prepare():
    prior = b.fresh.read(joint.PATH)
    ref = b.fresh.read(gate.PATH)
    source = b.fresh.read(gate.scope.PATH)
    assert digest(prior) == LOCK and digest(ref) == prior["parent"] == joint.LOCK
    assert (
        digest(source) == ref["inputs"] == old.LOCK
        and prior["initial"] == joint.initial().tolist()
    )
    _, v, table, _, _ = gate.h.training()
    costs = gate.costs(v, table)
    order = torch.tensor(b.fresh.read(old.PATH)["order"])
    assert (
        digest(order.tolist()) == ref["order"]
        and digest(costs.tolist()) == ref["costs"]
    )
    adjusted = conservative(costs)
    t, k = gate.direct(v).T
    ids = torch.arange(len(t))[t == 0]
    assert torch.equal(costs[ids, k[ids]], costs[ids, 2])
    assert torch.equal(adjusted[ids, k[ids]], costs[ids, 2])
    assert torch.equal(adjusted[:, 2], costs[:, 2])
    return (
        source,
        v,
        adjusted,
        order,
        {
            "duplicates": len(ids),
            "training": len(t),
            "penalized": int((costs < adjusted).sum()),
            "meanExtra": float((adjusted[:, :2] - costs[:, :2]).mean()),
            "digest": digest(adjusted.tolist()),
        },
    )


def run(path):
    data, v, costs, order, info = prepare()
    print(info, flush=True)
    x, _ = old.unpack(data["train"])
    net = joint.query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = joint.query.prepare(net, x)
    learned = {
        k: joint.learn(net, cache, x, v[:, 0], costs, order, k) for k in joint.TRAIN
    }
    hx, _ = old.unpack(data["held"])
    held, post = joint.query.prepare(net, hx)
    pred = joint.evaluate(net, held, hx, learned)
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1500,
        "parent": joint.LOCK,
        "reference": LOCK,
        "revision": joint.fit.fit.qwen.checkpoint.REVISION,
        "initial": joint.initial().tolist(),
        "costs": info,
        "trainPrep": prep,
        "heldPrep": post,
        "learned": learned,
        "ordinary": 0,
        **pred,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(p.parse_args().checkpoint)
    b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc), [k["error"] for k in doc["hooks"]])
