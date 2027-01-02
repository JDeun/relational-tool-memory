"""Compare the raw kernel and its sign-product expansion before representation loss."""

import json

import numpy as np
import rtm_repair_memodaydory_kitesnipe as k

g = k.g
SEEDS = range(121501001, 121501009)


def compare(rho, w, cue, eps):
    par = {"eps": eps}
    raw = k.task.table(None, g.f.kernel(rho), w, cue, par)
    coded = k.live.predict(w, rho, cue, par, True)
    return abs(raw - coded).max(1)


def missing():
    chars = np.stack(
        [
            np.prod(g.f.S[:, np.flatnonzero([(i >> j) & 1 for j in range(4)])], 1)
            for i in range(1, 16)
        ]
    )
    d = g.signed.__globals__
    empty = chars[(abs(chars @ d["W"].T)).max(1) == 0]
    return [len(empty), float(abs(d["DISTR"] @ empty.T).max())]


def trial(seed):
    rng = np.random.default_rng(seed)
    _, rho = g.train(rng)
    cue = np.tile(g.f.S, (35, 1))
    w = np.repeat(np.eye(35), 16, axis=0)
    errors = [compare(r, w, cue, 0.0) for r in (-1.0, -0.5, 0.0, 0.5, 1.0, rho)]
    x = rng.choice([-1, 1], (256, 4))
    tok, _ = g.l.extended(rng, x, 8)
    signs = tok[:, -1, :4].sign().numpy()
    p = rng.dirichlet(np.ones(35), len(x))
    errors.append(compare(rho, p, signs, 0.14))
    y = signs.copy()
    y[:, 0] *= -1
    tab = lambda z: k.live.predict(p, rho, z, {"eps": 0.14}, True)
    diff = abs(tab(signs) - tab(y)).max(1)
    return {
        "error": float(np.max(np.concatenate(errors))),
        "counts": [
            sum(map(len, errors)),
            sum(int((e > 1.0e-10).sum()) for e in errors),
            int((x != signs).sum()),
            int((diff > 1.0e-10).sum()),
        ],
    }


def study(seeds=SEEDS):
    return {"missing": missing(), "rows": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
