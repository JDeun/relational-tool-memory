"""R1235. Carry a past state assignment into the next sixteen predictions."""

import numpy as np
import rtm_trust_blocks_score as score
import torch

study, plan, b, digest = score.study.study, score.plan, score.b, score.digest
CUTS = score.study.CUTS
PATH = score.root / "rtm-autoresearch-1235-status.json.gz"


def propagate(args, h, ref, cut):
    first, prior, rows, error = args
    ledger = dict(zip(ref["steps"], ref["replies"], strict=True))
    before = np.zeros((4, len(first)))
    before[0] = first
    back = np.zeros_like(before)
    temp = np.zeros((64, len(first)))
    change = np.zeros((4, *temp.shape))
    fault = np.zeros_like(change)
    out = []
    for t, row in enumerate(rows[: cut + 16]):
        obs, base, same = plan.policy.age.decode(row, ledger.get(t), error)
        pred = temp @ obs
        evidence = pred.sum(-1)
        q = np.stack(
            [
                same * (before @ obs),
                same * (change.sum(2) @ pred),
                (fault * evidence[None, :, None]).sum(1) @ base,
                same * (back @ obs),
            ],
            axis=1,
        )
        norm = q.sum()
        assert norm > 0
        if t >= cut:
            out.append(q / norm)
        prob = obs.sum(1)
        before *= same * prob / norm
        back *= same * prob / norm
        change *= same * evidence[None, :, None] / norm
        fault *= evidence[None, :, None] * base.sum(1) / norm
        temp *= prob
        np.divide(temp, evidence[:, None], out=temp, where=evidence[:, None] > 0)
        # Tag the state after the current observation but before the next transition.
        if t == cut - 1:
            for i, v in enumerate((change, fault, back), 1):
                assert not v[1:].any()
                v[i] = v[0]
                v[0] = 0
        rate = h[1, :, None]
        back += ((change + fault) * rate).sum(1)
        for v in (change, fault):
            v[:, 1:] = v[:, :-1] * (1 - rate[:-1])
            v[:, 0] = 0.5 * h[0, t] * before
        before *= 1 - h[0, t]
        temp[1:] = temp[:-1].copy()
        temp[0] = prior
        assert abs(before.sum() + back.sum() + change.sum() + fault.sum() - 1) < 1e-10
    a = np.stack(out)
    assert a.shape == (16, 4, 4, 2) and a.min() >= 0
    np.testing.assert_allclose(
        a.sum(1), ref["joint"][cut : cut + 16], rtol=0, atol=1e-10
    )
    return a


def prepare():
    source, _ = study.inputs()
    doc = b.fresh.read(score.study.PATH)
    assert digest(doc) == score.LOCK
    entries, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, trained = plan.price.base.learn()
    assert trained == b.fresh.read(plan.price.PATH)["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    data = [None] * 128
    for i, v in enumerate(plan.more.trial.versions):
        blockid, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (_, args, _) in enumerate(
                plan.price.paths(weights, entries[str(v)], family, 1)
            ):
                idx = ((blockid * 4 + family) * 8 + j) * 2 + side
                ref = source["paths"][idx]["active"]
                parts = []
                for k, cut in enumerate(CUTS):
                    a = propagate(args, rates[3], ref, cut)
                    grouped = np.stack([a[:, 0], a[:, 1:].sum(1)], axis=1)
                    np.testing.assert_allclose(
                        grouped, doc["data"][idx][k]["mass"], rtol=0, atol=1e-10
                    )
                    parts.append(a.tolist())
                data[idx] = parts
        print(v, flush=True)
    return {"run": 1235, "source": score.LOCK, "data": data}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
