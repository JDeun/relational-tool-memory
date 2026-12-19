"""R1213. Pack only observation-derived beliefs reached under each prefix policy."""

import numpy as np
import rtm_trust_prefix as test
import torch

plan, root, b, digest = test.plan, test.root, test.b, test.digest
PATH = root / "rtm-autoresearch-1213-inputs.json.gz"
ORDER = (
    ("original", 1),
    ("original", 32),
    *((k, i) for k in ("active", "contrast") for i in (16, 32, 48)),
)


def prepare():
    data = plan.price.data
    raw = b.fresh.read(plan.PATH)
    doc = b.fresh.read(data.PATH)
    assert digest(raw) == test.prev.LOCK and digest(doc) == test.internal.direct.SOURCE
    rates, key = data.source.learn()
    assert key == doc["training"]
    f = data.freq.cumulative(rates[3, 0])
    rows = []
    for policy, step in ORDER:
        z = np.array([x[policy]["joint"] for x in raw["paths"]])
        assert z.shape == (128, 64, 4, 2)
        x = data.encode(z, f)[:, step - 1]
        if policy == "original":
            np.testing.assert_allclose(
                x, np.asarray(doc["held"]["x"])[:128, step - 1], rtol=0, atol=1e-10
            )
        same = np.asarray(raw["firstDifference"][policy]) >= step
        np.testing.assert_allclose(x[::2][same], x[1::2][same], rtol=0, atol=1e-12)
        rows.append(x)
    packed = np.stack(rows, 1)
    assert packed.shape == (128, 8, 16)
    return {
        "run": 1213,
        "source": test.prev.LOCK,
        "training": test.internal.direct.SOURCE,
        "bridges": doc["bridges"],
        "order": [list(v) for v in ORDER],
        "held": {"x": packed.tolist()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
