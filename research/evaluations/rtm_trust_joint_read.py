"""R1319. Read exactly the selected execution reply and replay the first seven checks."""

import numpy as np
import rtm_trust_joint_capture as cap
import rtm_trust_reroute as prior
import torch

sites, choice, plan, b, digest = cap.sites, cap.choice, cap.plan, cap.b, cap.digest
PATH = sites.root / "rtm-autoresearch-1319-joint.json.gz"
LOCK = "6444d34610cafbb511784f19e737ee6c7a48b8a499af2abcf37c435e3ca0aeb8"
OLD = "d83ee0f4d0ad72d400e5044f139fabec66f61e0186875e88a3b066cf7fdd0b41"


def apply(args, h, row, gate, read):
    picks = row["picks"]
    j = picks[gate]
    steps = row["steps"]
    t = steps[j]
    r = row["replies"][:7]
    ledger = dict(zip(steps[:7], r, strict=True))
    assert len(ledger) == 7 and len(set(steps)) == 8
    bit = read(t)
    actual = choice.add(args, t, bit)
    z = choice.prefix(actual, h, ledger, 64)[0]
    np.testing.assert_allclose(z[:t], row["seven"][:t], atol=1e-12, rtol=0)
    return {
        "steps": steps[:7],
        "replies": r,
        "stop": t,
        "answer": bit,
        "joint": z.tolist(),
    }


def prepare():
    doc = b.fresh.read(sites.PATH)
    raw = b.fresh.read(cap.PATH)
    reference = b.fresh.read(prior.PATH)
    orig = b.fresh.read(plan.PATH)
    assert digest(doc) == cap.LOCK == raw["choices"] and digest(raw) == LOCK
    assert digest(orig) == doc["source"] and digest(reference) == OLD
    rows = [None] * 128
    for i, _, v, _, g, args, h, _ in choice.paths(orig):
        saved = raw["entries"][i]
        info = doc["entries"][i]
        assert (
            saved["version"] == v
            and saved["group"] == g
            and saved["steps"] == info["wanted"]
        )
        answers = dict(zip(saved["steps"], saved["answers"], strict=True))
        paths = {}
        for name, row in info["arms"].items():
            for gate in sites.GATES:
                t = row["steps"][row["picks"][gate]]
                used = {t: answers[t]}
                result = apply(args, h, row, gate, used.__getitem__)
                if name == "active":
                    label = "risk_25" if gate == "risk" else gate
                    assert result == reference["paths"][i][label + "_stale"]
                paths[name + "_" + gate] = result
        rows[i] = paths
    cuts = {
        k: [
            prior.verify(a[k], c[k]) for a, c in zip(rows[::2], rows[1::2], strict=True)
        ]
        for k in rows[0]
    }
    return {"run": 1319, "source": LOCK, "paths": rows, "cut": cuts}


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, data)
    assert b.fresh.read(PATH) == data
    print(digest(data))
