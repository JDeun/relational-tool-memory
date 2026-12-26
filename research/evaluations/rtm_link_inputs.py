"""R1165. Remove tool labels and held future observations before fitting linked bits."""

import numpy as np
import rtm_age_history_bit_score as previous
import torch

bit = previous.bit
test, swap = bit.test, bit.swap
PATH = test.root / "rtm-autoresearch-1165-inputs.json.gz"


def subset(raw, training):
    x = np.array(raw["x"], dtype=np.float64)
    assert x.shape == (128 if training else 192, 64, 16)
    m = x[:, 31].copy()
    log = test.prior.log_change(m)
    doc = {"x": m.tolist(), "log": log.tolist()}
    if training:
        # R1039 order: [environment type, twin, parser, group].
        twin = np.arange(128) ^ 32
        category = swap.encode(test.prior.log_change(x[:, -1]))
        doc.update(twin=twin.tolist(), category=category.tolist())
    return doc


def prepare():
    source = test.b.fresh.read(test.data.PATH)
    assert test.digest(source) == test.direct.SOURCE
    train = subset(source["train"], True)
    held = subset(source["held"], False)
    assert set(held) == {"x", "log"}
    t, links, _ = swap.inputs()
    np.testing.assert_array_equal(np.asarray(held["log"]) > 0, links)
    tab = np.ones((2, 12))
    np.add.at(tab, ((np.asarray(train["log"]) > 0).astype(int), train["category"]), 0.5)
    np.testing.assert_array_equal(tab, t)
    return {
        "run": 1165,
        "source": test.direct.SOURCE,
        "bridges": source["bridges"],
        "train": train,
        "held": held,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc))
