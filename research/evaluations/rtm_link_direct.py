"""R1166–67. Exhaustive discrete and trainable direct baselines."""

import numpy as np
import rtm_link_fit as fit
import rtm_link_inputs as data
import torch

test, swap, bit = data.test, data.swap, data.bit
PATH = test.root / "rtm-autoresearch-1167-forecasts.json.gz"


def source():
    doc = test.b.fresh.read(data.PATH)
    assert test.digest(doc) == fit.DIGEST and doc == data.prepare()
    return doc


def select(cost, x, z, ref):
    loss = torch.cat(
        [cost.loss(p) for p in torch.tensor(x, dtype=torch.float64).split(32)]
    ).numpy()
    changed = (x != ref).sum(1)
    assert np.isfinite(loss).all()
    allowed = np.flatnonzero(loss <= loss.min() + 1e-12)
    choice = int(allowed[changed[allowed].argmin()])
    return (
        x[choice],
        z[choice],
        {"loss": loss.tolist(), "chosen": choice, "options": len(loss)},
    )


def finite(cost, train, held):
    ref = (train > 0).astype(int)
    values = np.unique(train)
    thresholds = np.r_[
        np.nextafter(values[0], -np.inf), (values[1:] + values[:-1]) / 2, values[-1]
    ]

    def threshold(z):
        return (z[None, :] > thresholds[:, None]).astype(int)

    a, b, meta = select(cost, threshold(train), threshold(held), ref)
    result = {"threshold": (a, b, meta | {"cut": float(thresholds[meta["chosen"]])})}
    words = (np.arange(2048)[:, None] >> np.arange(12)) & 1
    a, b, meta = select(
        cost, words[:, swap.encode(train)], words[:, swap.encode(held)], ref
    )
    result["codebook"] = (a, b, meta | {"code": words[meta["chosen"]].tolist()})
    return result


def learned(doc, name):
    reverse = name == "reverse"
    fn = test.direct.model.linear if name == "linear" else test.direct.model.bilinear
    x = doc["train"]["x"] + doc["held"]["x"]
    m, d, _ = test.direct.fit.inputs(x, "cpu", reverse)

    def score(w, i):
        sl = slice(32 * i, 32 * i + 32)
        return fn(m[sl], d[sl], w).sigmoid() - 0.5

    w, loss = fit.fit(doc["train"], score, "cpu")
    s = torch.cat([score(w, i) for i in range(10)])
    assert torch.isfinite(w).all() and w.norm() > 0
    assert not (fn(m, d, torch.zeros_like(w)).sigmoid() - 0.5).any()
    assert not (fn(m, torch.zeros_like(d), w).sigmoid() - 0.5).any()
    log = np.array(doc["train"]["log"] + doc["held"]["log"])
    flags = (log + 16 * s.numpy() > 0).astype(int)
    return (
        flags[:128],
        flags[128:],
        {"matrix": w.tolist(), "s": s.tolist(), "training": loss},
    )


def decode(tr, te, meta, cost, base, history):
    table = np.ones((2, 12))
    np.add.at(table, (tr, cost.c.cpu().numpy()), 0.5)
    blocks = []
    for plan, start, _, x, _, _ in swap.audit.blocks(history):
        order = np.asarray(plan["layouts"]["blocked"]["order"])[start : start + 16]
        ids = np.asarray(plan["take"])[order]
        own = bit.choose(x, te, ids, table)["table"]
        frozen = bit.choose(x, te, ids, base)["table"]
        blocks.append({"own": own.tolist(), "frozen": frozen.tolist()})
    loss = float(cost.loss(torch.tensor(tr, dtype=torch.float64)))
    return {
        "hardLoss": loss,
        "train": tr.tolist(),
        "bits": te.tolist(),
        "table": table.tolist(),
        "blocks": blocks,
        "fit": meta,
    }


def prepare():
    doc = source()
    train = doc["train"]
    cost = fit.Assignment(train["category"], train["twin"], "cpu")
    logs, held = np.asarray(train["log"]), np.asarray(doc["held"]["log"])
    options = finite(cost, logs, held)
    options["off"] = ((logs > 0).astype(int), (held > 0).astype(int), {})
    for name in ("linear", "bilinear", "reverse"):
        options[name] = learned(doc, name)
    base, _, _ = swap.inputs()
    history = test.b.fresh.read(swap.audit.study.archive(None))
    assert test.digest(history) == swap.audit.stream.DIRECT
    rows = {n: decode(*v, cost, base, history) for n, v in options.items()}
    assert rows["off"]["table"] == base.tolist()
    return {
        "run": 1167,
        "inputs": fit.DIGEST,
        "plans": swap.audit.stream.DIRECT,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc))
