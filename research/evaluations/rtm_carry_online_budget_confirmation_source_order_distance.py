"""R5712. Compare relative scores with a two-number directed mismatch cost."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_final as four

transfer = four.frozen
shared = transfer.previous
three = shared.frozen
source, check = shared.source, shared.check
REG = "7c7d60746aabced428102b9ecf0b4629290fa26b"
LOCK = "d872f065eaca73f272b01b50970cadccfdb2b5c4d0f1070030245f164b688758"
DEST = check.ROOT / "rtm-autoresearch-5712-confirmation-source-order_distance.json"
RAW = DEST.with_suffix(".npz")
METHODS = shared.live.METHODS[:4]


def weights(parts):
    # f(a,a)-f(a,1-a). The common reference-dependent offset cancels.
    if parts.shape[-1] != 4 or not np.isfinite(parts).all():
        raise ValueError("Four scores required")
    return parts[..., [0, 3]] - parts[..., [1, 2]]


def exhaustive(f, bias, width=6):
    rows = np.asarray(list(np.ndindex(*(2,) * width)), dtype=int)
    ref = rows[:, None, :]
    peer = rows[None, :, :]
    model = f[2 * ref + peer].sum(-1) + bias
    d = weights(f)
    compressed = -(d[ref] * (ref != peer)).sum(-1)

    def probability(x):
        return np.exp(-np.logaddexp(0, x[:, None, :] - x[:, :, None]))

    return abs(probability(model) - probability(compressed)).max()


def compare(d, old):
    # The only model-derived inputs on this computation path are the two
    # mismatch penalties per backbone, seed and method.
    if old.ndim != 3 or old.shape[1] != 5 or not ((old == 0) | (old == 1)).all():
        raise ValueError("Expected five observed bit records")
    ref = old[:, :1]
    diff = old[:, 1:] != ref
    counts = np.stack([(diff & (ref == v)).sum(-1) for v in (0, 1)], -1).reshape(
        len(old), 2, 2, 2
    )
    cost = np.einsum("bsmj,ntpj->nbsmtp", d, counts)
    mass = np.exp(cost.min(-1, keepdims=True) - cost)
    return mass / mass.sum(-1, keepdims=True)


def choose(old, now, link):
    # Compute the preferred sentinel, then evaluate the value of information.
    changed = (old[:, 0] != now).any(-1)
    peer = link[..., 0, :].argmax(-1)
    p = link[..., 0, :].max(-1)
    u = link[..., 1, :]
    gain = 0.5 * (u**2).mean(-1) * p / (2 - p)
    which = (old[:, 1:3] != now[:, None]).argmax(-1)
    pair = which[np.arange(len(old))[:, None, None, None], peer]
    query = changed[:, None, None, None] & (gain > three.PRICE)
    return np.where(query[..., None], np.stack((peer, pair), -1), -1)


def forecasts(old, now, link, actions, reply, options):
    base = (old[:, 0] != now).any(-1).astype(float) * 0.5
    mass = np.broadcast_to(base[:, None, None, None], actions.shape[:-1]).copy()
    # Read exactly each method's own saved outcome.
    where = np.nonzero(actions[..., 0] >= 0)
    i = where[0]
    peer, pair = actions[where].T
    strings = reply[i, peer, pair]
    seen = np.array(options)[pair]
    if not (strings[:, None] == seen).any(-1).all():
        raise ValueError("Required reply is absent")
    different = (strings == seen[:, 1]) != old[i, 1 + peer, pair]
    p = link[where + (np.zeros_like(i), peer)]
    mass[where] = np.where(different, 1.0, (1 - p) / (2 - p))
    u = link[..., 1, :]
    return u * base[:, None, None, None, None], u * mass[..., None]


def expand(p, old, now):
    y = (old[:, 3:, None] == three.data.CODES).all(-1)
    z = (now[:, None] == three.data.CODES).all(-1)
    return (
        y[:, None, None, None] * (1 - p[..., None])
        + z[:, None, None, None, None] * p[..., None]
    )


def replay(d, path, four_stage):
    with np.load(path) as f:
        if four_stage:
            codes = transfer.CODES[f["classes"]]
            old, now = codes[:, :5], codes[:, 5]
            options = transfer.tools.options(transfer.CH[1])
        else:
            old, now = f["old"], f["current"]
            options = three.native.options(three.CH[1])
        link = compare(d, old)
        action = choose(old, now, link)
        original = f["action"][:, :, :, :4]
        np.testing.assert_array_equal(action, original)
        prior, post = forecasts(old, now, link, action, f["reply"], options)
        values = [link, prior, post]
        if not four_stage:
            values[1:] = [expand(x, old, now) for x in values[1:]]
        err = []
        for key, x in zip(("link", "before", "after"), values, strict=True):
            target = f[key][:, :, :, :4]
            np.testing.assert_allclose(x, target, rtol=0, atol=1e-10)
            err.append(abs(x - target).max(axis=(0, *range(4, x.ndim))))
        return np.stack(err, axis=-1), action, prior, post


def report():
    source.prev.verify(four.DEST, LOCK)
    source.prev.verify(transfer.DEST, four.LOCK)
    source.prev.verify(shared.DEST, transfer.LOCK)
    parts, bias = shared.inputs()
    parts = parts[:, :, :4]
    bias = bias[:, :, :4]
    d = weights(parts)
    if not (d > 0).all():
        raise ArithmeticError("Negative mismatch penalties")
    exhaustive_error = np.empty(d.shape[:-1])
    for ix in np.ndindex(d.shape[:-1]):
        exhaustive_error[ix] = exhaustive(parts[ix], bias[ix])
    if not (exhaustive_error <= 1e-10).all():
        raise ArithmeticError("Exhaustive equivalence failed")
    raw = {"penalty": d, "exhaustive": exhaustive_error}
    errors = []
    for number, path in ((3, shared.RAW), (4, transfer.RAW)):
        err, action, prior, post = replay(d, path, number == 4)
        errors.append(err)
        raw.update(
            {
                f"action{number}": action,
                f"before{number}": prior,
                f"after{number}": post,
            }
        )
    raw["error"] = np.stack(errors)
    doc = {
        "run": 5712,
        "source": LOCK,
        "registration": REG,
        "training": shared.TRAIN,
        "models": shared.LIVE,
        "names": three.NAMES,
        "seeds": shared.live.SEEDS,
        "methods": METHODS,
        "triples": 64**3,
        "cases": [three.N, transfer.N],
        "penalty": d.tolist(),
        "maxExhaustive": float(exhaustive_error.max()),
        "maxError": raw["error"].max((1, 2, 3)).tolist(),
        "decisionChanges": 0,
        "axes": {
            "penalty": "backbone seed method reference bit",
            "exhaustive": "backbone seed method",
            "error": "stage count (3,4) backbone seed method link/before/after",
            "action": "environment backbone seed method peer and witness",
            "before": "mass on current anchor by target before check",
            "after": "mass on current anchor by target after own check",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "training",
            "models",
            "names",
            "seeds",
            "methods",
            "triples",
            "cases",
        ),
    )
