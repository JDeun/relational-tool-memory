"""R1156–57. Detect assignment swaps without changing the values in memory."""

import numpy as np
import rtm_age_history_sign as sign
import torch

audit, test = sign.audit, sign.test
PATH = test.root / "rtm-autoresearch-1157-choices.json.gz"
I, J = np.triu_indices(16, 1)
MASK = np.eye(16)[I] + np.eye(16)[J]
INDEX = np.broadcast_to(np.arange(16), (len(I), 16)).copy()
INDEX[np.arange(len(I)), I] = J
INDEX[np.arange(len(I)), J] = I


def encode(z):
    return 2 * np.searchsorted(sign.BINS, abs(z), side="right") + (z > 0)


def inputs():
    d = test.b.fresh.read(test.data.PATH)
    assert test.digest(d) == test.direct.SOURCE and set(d["held"]) == {"x"}
    train, held = (
        test.prior.log_change(np.asarray(d[k]["x"])).reshape(-1, 64)
        for k in ("train", "held")
    )
    table = np.ones((2, 12))
    np.add.at(table, ((train[:, 31] > 0).astype(int), encode(train[:, -1])), 0.5)
    return table, (held[:, 31] > 0).astype(int), held[:, -1]


def pairing(bits, observed, table):
    z = encode(observed)
    a = table[bits[I], z[:, J]] * table[bits[J], z[:, I]]
    d = table[bits[I], z[:, I]] * table[bits[J], z[:, J]]
    ratios = a / d
    ratios /= ratios.sum(1, keepdims=True)
    return ratios @ MASK


def choices(w, x, bit, table, signs):
    assert x.shape == (16, 2) and bit.shape == (16,)
    obs = x[INDEX]
    z = np.log(obs[..., 1]) - np.log(obs[..., 0])
    signed = sign.ratio(signs, obs)
    path = audit.choose(w, obs)["prob"]
    joint = signed * path
    same = z > 0
    out = {
        "sign": audit.ties(signed / signed.sum(1, keepdims=True)),
        "combined": audit.ties(joint / joint.sum(1, keepdims=True)),
        "bit": audit.ties((same != bit).astype(float)),
        "rotated": audit.ties((same != np.roll(bit, 1)).astype(float)),
        "table": audit.ties(pairing(bit, z, table)),
    }
    return {k: v.tolist() for k, v in out.items()}


def prepare():
    doc = audit.stream.verified(None, audit.stream.DIRECT)
    table, bits, last = inputs()
    signs = sign.learn()
    np.testing.assert_allclose(np.log(doc["evidence"]), last, atol=1e-10, rtol=0)
    rows = []
    for plan, start, w, x, _, _ in audit.blocks(doc):
        order = np.asarray(plan["layouts"]["blocked"]["order"])[start : start + 16]
        ids = np.asarray(plan["take"])[order]
        linked = bits[ids]
        rows.append(
            {
                "seed": plan["seed"],
                "start": start,
                "bits": linked.tolist(),
                "choices": choices(w, x, linked, table, signs),
            }
        )
    return {
        "run": 1157,
        "source": audit.stream.DIRECT,
        "inputs": test.direct.SOURCE,
        "table": table.tolist(),
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc), doc["table"])
