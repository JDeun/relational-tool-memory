"""R1884. Cross the frozen reader and writes, or break just one history link."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_probe_temporal as study
import torch

PATH = study.PATH.with_name("rtm-autoresearch-1884-temporal-cross.npz")
LOCK = "4edaad708d7b865539561b32be86f8e08181c352dcd0c778b3603091c4319c62"
NAMES = (
    "internal",
    "toMixed",
    "fromMixed",
    "mixed",
    "swapPast",
    "swapRelation",
    "toProduct",
    "restored",
)


def permutation(lag):
    row, time = np.where(lag.reshape(-1, lag.shape[-1]) > 0)
    order = np.arange(len(time))
    for t in np.unique(time):
        idx = np.flatnonzero(time == t)
        order[idx] = np.roll(idx, len(idx) // 2)
        if len(idx) > 1:
            assert np.all(row[idx] != row[order[idx]])
    np.testing.assert_array_equal(time[order], time)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(time)))
    return order


@torch.no_grad()
def evaluate(reader, x, b, w, k):
    z = study.write(x.reshape(-1, 2, 8), w)
    s = torch.cat([reader.score(v, k) for v in z.split(256)])
    return study.predict(b.reshape(-1, 3, 2), s).reshape(2, -1).numpy()


def prepare(path):
    assert study.sha(study.PATH) == LOCK
    with np.load(study.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == study.KINDS
        raw = f["predictions"]
        w, h = torch.from_numpy(f["weights"][[0, 2]])
        lag = f["lag"]
    x, b, steps = study.held()
    np.testing.assert_array_equal(steps, lag)
    order = permutation(lag)
    inv = np.argsort(order)
    reader = study.net.Reader(path)
    before = reader.base.net.ordinary()
    results = []
    for name in NAMES:
        a = x.clone()
        if name in ("swapPast", "swapRelation", "restored"):
            pos = int(name == "swapRelation")
            a[:, :, pos] = x[:, order, pos]
            if name == "restored":
                a[:, :, pos] = a[:, inv, pos]
                assert torch.equal(a, x)
        weight = h if name in ("fromMixed", "mixed") else w
        kind = (
            "mixed"
            if name in ("toMixed", "mixed")
            else "direct"
            if name == "toProduct"
            else "internal"
        )
        p = evaluate(reader, a, b, weight, kind)
        results.append(p)
        print(name, flush=True)
    np.testing.assert_allclose(results[0], raw[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(results[3], raw[2], rtol=0, atol=1e-11)
    np.testing.assert_array_equal(results[0], results[-1])
    assert torch.equal(reader.base.net.ordinary(), before)
    return {
        "source": np.array(LOCK),
        "names": np.array(NAMES),
        "order": order,
        "p": np.stack(results),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.sha(PATH), (doc["order"] != np.arange(len(doc["order"]))).sum())
