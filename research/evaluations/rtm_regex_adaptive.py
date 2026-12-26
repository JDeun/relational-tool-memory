"""R5802. Blinded audit histories with uncertain change times and persistence."""

import numpy as np
import rtm_regex_adaptive_ceiling as law
import rtm_regex_alert as old

load, save = old.load, old.save

REG = law.REG
INPUT = "67a514f39b0618689f56555412bf1dc93c396d2d4fabef92b5e9d4f875914ed1"
PREVIOUS = "8ad4ab6fecaff121e415e80b42587af353365b3b"
DEST = old.ROOT / "rtm-autoresearch-5802-regex-adaptive.json"
TRAIN = (580101, 580102, 580103)
TEST = 580104
N, D, PAIRS, FEE = old.N, old.D, old.PAIRS, old.FEE
ARMS = tuple(f"{level}-{arm}" for level in ("half", "full") for arm in old.ARMS[:7]) + (
    "old",
    "mixed",
)
DIRECT = (3, 4, 5, 10, 11, 12, 14, 15)
PRIMARY_CONTROLS = (*range(1, 7), *range(8, 16))
TIE = 1e-12


def prior(history):
    return law.infer(history)[1]


def encode(history, action=0, reply=None):
    return old.encode(history, action, reply, prior_fn=prior)


def choose(prob):
    return old.choose(prob, tie_tolerance=TIE)


def sample(rng, alpha, cut):
    n = len(cut)
    regime = np.empty((2, n, 3))
    for a in np.unique(alpha):
        index = alpha == a
        regime[:, index] = rng.dirichlet([a] * 3, size=(2, index.sum()))
    a, b = regime
    p = np.where(
        np.arange(12)[None, :, None] < cut[:, None, None], a[:, None], b[:, None]
    )
    history = (rng.random((n, 12, 1)) > p.cumsum(-1)[..., :2]).sum(-1).astype(np.uint8)
    return history, b, cut


def dev(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    a = rng.choice([0.25, 1.0, 3.0], D)
    k = rng.choice([0, 2, 5, 7, 10], D, p=[0.5, 0.125, 0.125, 0.125, 0.125])
    history, p, _ = sample(rng, a, k)
    labels = (rng.random((D, 1)) > p.cumsum(-1)[:, :2]).sum(-1).astype(np.uint8)
    return history, labels


def held():
    rng = np.random.Generator(np.random.PCG64(TEST))
    groups = []
    for alpha in (0.18, 1.7):
        for change in (False, True):
            k = rng.choice([3, 9], N // 4) if change else np.zeros(N // 4, dtype=int)
            groups.append(sample(rng, np.full(len(k), alpha), k))
    h, p, cut = map(np.concatenate, zip(*groups, strict=True))
    return h, p, cut, rng.permutation(N)


def report():
    h, y = map(np.stack, zip(*(dev(seed) for seed in TRAIN), strict=True))
    test, _, _, order = held()
    test = test[order]
    learned = set(map(bytes, h.reshape(-1, 12)))
    novel = np.array([bytes(row) not in learned for row in test])
    return (
        {
            "run": 5802,
            "registration": REG,
            "previous": PREVIOUS,
            "seeds": TRAIN,
            "testSeed": TEST,
            "training": D,
            "held": N,
            "unique": len(set(map(bytes, test))),
            "novel": int(novel.sum()),
            "uniqueNovel": len(set(map(bytes, test[novel]))),
            "labels": [np.bincount(row, minlength=3).tolist() for row in y],
            "arms": ARMS,
            "controls": PRIMARY_CONTROLS,
            "tolerance": TIE,
            "axes": "history=development sample,row,12 audits; labels=development sample,row; test=shuffled row,12 audits; novel=absent in all three development samples",
        },
        {"history": h, "labels": y, "test": test, "novel": novel},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(DEST, *report())
