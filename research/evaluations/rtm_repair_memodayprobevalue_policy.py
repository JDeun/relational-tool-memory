"""R9016. Choose four extra probes using only the first sixteen returned observations."""

import numpy as np
import rtm_repair_memodaypriority_sql as sql
import rtm_repair_memodayprobevalue_data as data
import rtm_repair_memodayprobevalue_direct as direct
from rtm_repair_memodayprobevalue_fit import posterior, terms


def top_four(values, order):
    if (
        values.shape != order.shape
        or values.shape[-1] != 8
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid scheduling inputs")
    rank = np.argsort(order, axis=-1)
    perm = np.lexsort((rank, -values), axis=-1)
    return np.argsort(perm, axis=-1) < 4


def choose(h, a, y, order, model, rate):
    idx = int(model["mask"]) - 1
    x = terms(h, a, y)[..., idx]
    gain = model["gain"][idx, (x > 0).astype(int)]
    priors = (data.RATES, (rate,))
    direct_est = [direct.expected(h, a, y, rates) for rates in priors]
    values = np.stack([gain, direct_est[0][1], direct_est[1][1]], axis=1)
    m = top_four(gain, order)
    selected = np.stack(
        [
            m,
            top_four(np.zeros_like(gain), order),
            top_four(-gain, order),
            m,
            top_four(values[:, 1], order),
            top_four(values[:, 2], order),
            m,
        ],
        axis=1,
    )
    return selected, values


def reply(db, g, a, mask, t):
    _, b, y = db.query(8 * g + a[g, t], 0, mask[g, t])
    return 1 if b == y else -1


def observations(obs, r, model):
    a = obs["actions"]
    n = len(a)
    h = np.empty((n, 8, 8), dtype=np.int64)
    initial = np.empty((n, 8, 2), dtype=np.int64)
    # All seven paths have the same first sixteen observations.
    for w, seed in enumerate(obs["seeds"]):
        with sql.Service(seed, r) as db:
            rows = db.history()[:, 0]
            h[w] = np.where(rows[:, 1] == rows[:, 2], 1, -1).reshape(8, 8)
            for g, t in np.ndindex(8, 2):
                initial[w, g, t] = reply(db, g, a[w], obs["corrupt"][w], t)
    selected, gain = choose(h, a, initial, obs["order"], model, data.RATES[r])
    observed = np.zeros((n, 7, 8, 3), dtype=np.int64)
    observed[..., :2] = initial[:, None]
    for w, seed in enumerate(obs["seeds"]):
        with sql.Service(seed, r) as db:
            for k, g in zip(*np.nonzero(selected[w]), strict=True):
                observed[w, k, g, 2] = reply(db, int(g), a[w], obs["corrupt"][w], 2)
    if not (np.count_nonzero(observed, axis=(-2, -1)) == 20).all():
        raise ValueError("Incorrect diagnostic budget")
    return h, selected, observed, gain


def estimate(h, a, y, selected, w, rate):
    p = [posterior(h, a, y[:, k], w, k == 3) for k in range(4)]
    for k, rates in ((4, data.RATES), (5, (rate,)), (6, data.RATES)):
        m = selected[:, k]
        prob, _ = direct.expected(h, a, y[:, k, :, :2], rates)
        prob[m] = direct.posterior(h[m], a[m], y[:, k][m], rates)
        p.append(prob)
    return np.stack(p, axis=1).reshape(len(a), 7, 64)


def rollout(obs, r, model):
    h, selected, y, gain = observations(obs, r, model)
    p = estimate(h, obs["actions"], y, selected, model["params"], data.RATES[r])
    return {
        "prob": p,
        "selected": selected,
        "observed": y,
        "expected": gain,
        "history": h,
    }


def report():
    obs = data.read(9014)
    model = data.read(9015)
    out = [rollout(obs, r, model) for r in range(3)]
    return {
        "run": 9016,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9014, 9015)],
        "arms": data.ARMS,
        "layout": "Regime, world, path, group. Sixteen shared replies followed by four selected replies per method. Unobserved probes are zero. Expected gains for learned, mixture and known-condition models. No labels.",
    }, {k: np.stack([r[k] for r in out]) for k in out[0]}


if __name__ == "__main__":
    data.io.save(data.file(9016, "policy"), *report())
