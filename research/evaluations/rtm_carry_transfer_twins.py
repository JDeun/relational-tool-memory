"""R2060. Pair delivered prefixes differing only in the most recent confirmation."""

import numpy as np
import rtm_carry_transfer_expire as model
import torch

PATH = model.PATH.with_name("rtm-autoresearch-2060-size-twins.npz")


def pairs(paths, steps, slot):
    n, k, t = slot.shape
    assert (
        paths.shape == (n, k) and len(steps) == n and np.all(np.diff(steps, axis=1) > 0)
    )
    index = model.features.drift.study.first_index(slot)
    table = []
    total = 0
    for h, times in enumerate(steps):
        for j, left in enumerate(times):
            if j == 0:
                continue
            right = times[j + 1] if j + 1 < len(times) else t
            by_prefix = {}
            for i, word in enumerate(paths[h]):
                by_prefix.setdefault(int(word) % (2 << j), i)
            for word, i in sorted(by_prefix.items()):
                if word >= 1 << j or word + (1 << j) not in by_prefix:
                    continue
                other = by_prefix[word + (1 << j)]
                for now in range(left, right):
                    total += 1
                    s = int(slot[h, i, now])
                    if not s or s != slot[h, other, now]:
                        continue
                    start = index[h, i, now]
                    if start >= left:
                        continue
                    assert start == index[h, other, now]
                    assert slot[h, other, start] == s and s <= j
                    table.append([h, now, word, j, i, other, s, start])
    return np.asarray(table, dtype=np.int64).reshape(-1, 8), total


def prepare():
    assert model.basis.sha(model.features.PATH) == model.read.LOCK
    doc = model.panel.read(model.features.PATH)
    groups, _, _ = model.groups(doc)
    table, total = pairs(doc["paths"], doc["steps"], doc["slot"])
    h, t, w, j, i, k, s, first = table.T
    assert len(table) > 0 and len(np.unique(table[:, :3], axis=0)) == len(table)
    paths = doc["paths"]
    np.testing.assert_array_equal(paths[h, i] % (2 << j), w)
    np.testing.assert_array_equal(paths[h, k] % (2 << j), w + (1 << j))
    assert (groups["new"][h, i, t] & groups["new"][h, k, t]).all()
    assert (groups["first"][h, i, first] & groups["first"][h, k, first]).all()
    np.testing.assert_allclose(
        doc["x"][h, i, first], doc["x"][h, k, first], rtol=0, atol=1e-10
    )
    # Check the original lookup was already complete on both branches.
    decisions = doc["decisions"]
    word = paths[h, i] ^ doc["original"][h]
    col = decisions[h, 1, word]
    rank = decisions[h, 0, word]
    second = paths[h, k] ^ doc["original"][h]
    np.testing.assert_array_equal(decisions[h, :, word], decisions[h, :, second])
    assert (
        (doc["steps"][h, rank] <= first).all()
        and (rank < j).all()
        and (col != s - 1).all()
    )
    assert ((paths[h, i] >> col) & 1 == (paths[h, k] >> col) & 1).all()
    return {
        "pairs": table,
        "candidateCount": np.array(total),
        "source": np.array(model.read.LOCK),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    model.features.fresh.save(PATH, doc)
    print(
        int(doc["candidateCount"]),
        len(doc["pairs"]),
        len(np.unique(doc["pairs"][:, 0])),
    )
