"""Lossless variable-width sign cache under a preselected pending measurement."""

import json

import numpy as np
import rtm_repair_memodaydory_ebonyjay as e
import rtm_repair_memodaydory_glowpetrel as code

d, h, m, p = e.d, e.h, e.m, e.p
SEEDS = range(78901001, 78901007)


def compress(row):
    keys = (
        np.stack([np.sign(row.base + y * row.cross) for y in (-1, 0, 1)], 3)
        .astype(int)
        .reshape(len(row.base), 12, 3)
    )
    out = np.empty_like(keys)
    offset = 0
    short = 0
    for j, z in enumerate(keys.tolist()):
        buf = code.encode(tuple(map(tuple, z)))
        vals, used = code.decode(buf)
        assert len(buf) == used
        out[j] = vals
        short += int(used == 4)
        offset += used
    assert np.array_equal(keys, out)
    return out.reshape(-1, 4, 3, 3), short, offset


def assess(w, param):
    s = e.f.track(d.prefix(w), param)
    ids = e.g.choices(s, param)["pair"]
    pending = e.build(s, param, ids)[0]
    matrix, short, nbytes = compress(pending)
    x = d.history(w, ids)[:, -1]
    y = x.sum((1, 2)).astype(int)
    table = matrix[np.arange(len(s)), :, :, 1 + y]
    full = e.f.read(e.f.assimilate(s, x, e.f.law(param, 7)[0]) @ param[1], param)
    diff = int(np.count_nonzero(table != np.sign(full)))
    scores = {"coded": p.take(table, w.task), "full": p.take(full, w.task)}
    return {
        "scores": m.grade(w.task, h.query(w), scores, "full"),
        "short": short,
        "nbytes": nbytes,
        "different": diff,
        "checks": int(matrix.size),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    return [assess(d.draw(rng, 128, mode), param) for mode in d.MODES]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
