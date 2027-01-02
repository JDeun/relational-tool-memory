"""R8953. Apply frozen resource gates and track changes in early decisions."""

import numpy as np
import rtm_repair_memodaybudgetexit_score as previous
import rtm_repair_memodaynewexit_data as data

SEED = 894807


def summarize(raw, ep, lock, truth):
    baseline = previous.summarize(raw, lock, truth)
    ok = lock["pred"] == truth["target"]
    selected = ep["choice"] == truth["source"]
    early = np.stack([r["early"][3] for r in raw]).astype(bool)
    direct, routed = ok[:, 1], ok[:, 3]
    gain = routed & ~direct
    loss = direct & ~routed
    if (gain & ~early).any() or (loss & ~early).any():
        raise ValueError("Unexplained change outside early stops")

    def grouped(ids, n):
        return np.stack([ok[:, :, ids == k].sum((2, 3)) for k in range(n)], axis=-1)

    idx = np.arange(64)
    difference = (gain.astype(int) - loss).reshape(2, 32, 8).sum(-1)
    samples = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    return baseline | {
        "sourceHits": np.asarray(selected.sum()),
        "byGroup": grouped(ep["group"], 3),
        "byDomain": grouped(idx // 32, 2),
        "byLanguage": grouped(idx % 2, 2),
        "flips": np.stack([gain, loss], axis=1).sum((2, 3)),
        "earlyRightWrong": np.stack(
            [early[:, s].sum((1, 2)) for s in (selected, ~selected)], axis=1
        ),
        "ciHits": np.quantile(difference[:, samples].sum(-1), [0.025, 0.975], axis=1).T,
    }


def report():
    ep, q, g, lock = map(data.read, range(8949, 8953))
    return {
        "run": 8953,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8948, 8953)],
        "seed": SEED,
        "comparisons": previous.COMPARISONS,
        "layout": "Same R8946 gates and units. Hits by checked/uncertain/stable, library/planetarium, English/Korean. Gains and losses of adaptive internal vs full internal. Exits under correct and incorrect sources. Paired bootstrap by 32 bilingual questions in hits.",
    }, summarize([q, g], ep, lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8953, "score"), *report())
