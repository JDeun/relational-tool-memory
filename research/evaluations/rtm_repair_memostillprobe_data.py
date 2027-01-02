"""R8362. Three diagnostics for every delivered bit and paired training folds."""

import numpy as np
import rtm_repair_memostill_data as p
from rtm_repair_memopair_support import table

io, PINS, MODELS = p.io, p.PINS, p.MODELS
REG = "bb80a3fd09e15ded9c14a19708d060e79972fb5a"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostillprobe-{label}.json"


DEST = file(8362, "data")


def catalog(y):
    r = table()
    support = np.isin(np.count_nonzero(y[:, None] != r, axis=2), [1, 3])
    first = (support.astype(int) @ r == 2).argmax(1)
    match = r[:, first].T[:, None, :] == np.arange(2)[None, :, None]
    a = match & support[:, None]
    b = match & ~support[:, None]
    eq = np.testing.assert_array_equal
    eq(a.sum(-1), 2)
    eq(b.sum(-1), 2)
    votesA = a.astype(int) @ r
    votesB = b.astype(int) @ r
    check = np.abs(votesA - votesB) == 2
    split = (votesA == 1) & (votesB == 1)
    eq(check.sum(-1), 1)
    eq(split.sum(-1), 2)
    split_ids = np.nonzero(split)[-1].reshape(len(y), 2, 2)
    probes = np.concatenate((check.argmax(-1)[..., None], split_ids), axis=2)
    eq((probes == first[:, None, None]).any(), False)
    return {"choice": first, "support": support, "agree": match, "probes": probes}


def report():
    import rtm_repair_memofollow_en as en
    import rtm_repair_memofollow_ko as ko
    from rtm_repair_memostillprobe_bound import analyze

    full = table().repeat(8, axis=0)
    full[np.arange(64), np.arange(64) % 8] ^= 1
    v = io.load(p.DEST, PINS[8350])
    more = catalog(v["episode"])
    eq = np.testing.assert_array_equal
    for y, out in [(full, catalog(full)), (v["episode"], more)]:
        other = analyze(y)
        inv = catalog(1 - y)
        for k, data in out.items():
            eq(data, other[k])
            eq(~data if k == "support" else data, inv[k])
    families = {s: g for g, group in enumerate((*en.TRAIN, *ko.TRAIN)) for s in group}
    train_group = np.array([families[word] for word in v["conditions"][:128]])
    eq(np.bincount(train_group), 8)
    return {
        "run": 8362,
        "registration": REG,
        "sources": [PINS[8350]],
        "layout": "Enumerate the unique history test and two shared splits for both first replies. No observed replies or evaluation outcomes.",
    }, {**more, "trainGroup": train_group, "allProbes": catalog(full)["probes"]}


if __name__ == "__main__":
    io.save(DEST, *report())
