"""One more report session with a fitted transfer law and recorded actions."""

import json
from functools import cache
from random import Random

import numpy as np
from rtm_repair_memodaydory_peachfinch import LAWS, transfer, w
from rtm_repair_memodaydory_snowfinchbird import groups

SEEDS = range(46301001, 46301004)
PRICE = 1 / 4096


@cache
def inputs():
    rows = w.channel()[1]
    mat = np.array(((1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1)))
    report, den = groups(True)
    check = np.vstack((np.ones(4), np.asarray(report, dtype=float) / den))
    assert np.allclose(check[1:].sum(0), 1)
    logs = list(w.r.f.logs(("VN", "VN")))
    names = {t: k for k, t in enumerate(logs)}

    def flip(log):
        (r, a, o), b = log[0]
        return (((-r, a, o), b),) + log[1:]

    ix = np.array([names[flip(t)] for t in logs])
    assert np.array_equal(ix[ix], np.arange(1024))
    values = np.einsum("ikd,bk->kibd", rows @ mat, check)
    return values, ix


def choose(prior):
    hist, ix = inputs()
    state = np.einsum("nk,kibd->nibd", prior, hist)
    mass = state[:, :, 0, 2]
    best = np.abs(state[:, :, :, :2]).sum(-1)
    ask = (best[:, :, 1:].sum(2) - best[:, :, 0]) > 4 * PRICE * mass
    sign = np.where(state[:, :, :, :2] >= 0, 1, -1)
    assert np.array_equal(state[:, ix][:, ix], state)
    assert np.array_equal(sign[:, ix][:, ix], sign)
    return ask, sign


def analyze(prior, repair):
    table, ix = inputs()
    ask, sign = choose(prior)

    def average(flags, pred):
        if flags is None:
            return pred.mean(0)
        return (pred * flags[:, :, None, None]).mean(0)

    def eval_plan(flags, guess):
        asks = flags.mean(0)
        take = np.concatenate(
            (average(~flags, guess[:, :, :1]), average(flags, guess[:, :, 1:])), axis=1
        )
        errors = 0.5 - np.einsum("ibd,kibd->k", take, table[:, :, :, :2]) * 0.25
        using = table[:, :, 0, 2] @ asks
        return np.stack((errors + PRICE * using, using, errors), axis=1)

    all_scores = average(None, sign)
    stop = 0.5 - np.einsum("id,kid->k", all_scores[:, 0], table[:, :, 0, :2]) * 0.25
    always = (
        0.5
        - np.einsum("ibd,kibd->k", all_scores[:, 1:], table[:, :, 1:, :2]) * 0.25
        + PRICE
    )
    out = {
        "stop": stop[:, None],
        "always": always[:, None],
        "select": eval_plan(ask, sign),
    }
    if repair:
        wrong = ask[:, ix]
        out.update(late=eval_plan(wrong, sign), never=eval_plan(wrong, sign[:, ix]))
        out["different"] = (table[:, :, 0, 2] @ (wrong != ask).mean(0))[:, None]
    return out


def trial(seed):
    rng = Random(seed)
    model = w.learn(rng)["em"]
    laws = dict(
        ignore=w.UNIFORM,
        em=model,
        blend=(model + w.UNIFORM) / 2,
        **{"true_" + k: law for k, law in LAWS.items()},
    )
    scores = {k: [] for k in laws}
    for i in range(4):
        old = w.evidence(w.logs(rng, [i] * 16, 64))
        for key, law in laws.items():
            pi = transfer(old, law)
            if key == "ignore" or key == "true_independent":
                pi = pi[:1]
            scores[key].append(analyze(pi, key == "em"))
    data = {}
    for mode, law in LAWS.items():
        selected = {}
        for name in ("ignore", "em", "blend", "true_" + mode):
            rows = scores[name]
            selected["oracle" if name.startswith("true_") else name] = {
                k: np.einsum("ij,ijm->m", law, np.stack([t[k] for t in rows])).tolist()
                for k in rows[0]
            }
        data[mode] = selected
    assert all(
        abs(
            t["ignore"]["select"][0]
            - t["ignore"]["select"][2]
            - PRICE * t["ignore"]["select"][1]
        )
        < 1.0e-10
        for t in data.values()
    )
    return {"seed": seed, "rows": data}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
