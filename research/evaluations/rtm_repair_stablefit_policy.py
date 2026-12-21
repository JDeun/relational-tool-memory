"""R7306. Suppress a middle write if deleting a training panel reverses its direction."""

import numpy as np
import rtm_repair_grounded_policy as prior
import rtm_repair_spancheck_policy as dev
from rtm_repair_reliant_audit import _vote

io, PINS = prior.io, prior.PINS
REG = "8c309bb5df9d8033dddde475fd1cb3e63b80163a"
SOURCES = (*dev.SOURCES, 7300, 7301, 7302, 7303)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-stablefit-{label}.json"


DEST = file(7306, "policy")


def weights(j):
    training = dev.panels(j)
    return np.array([prior.src.fit(training[:i] + training[i + 1 :]) for i in range(5)])


def directions(data, hidden, readers):
    x = prior.src.design(data, hidden)
    if readers.shape != (6, x.shape[-1]) or not np.isfinite(readers).all():
        raise ValueError("Six matching readers required")
    parts = np.einsum("tvid,rd->rtvi", x, readers).clip(-1, 1)
    scores = np.einsum("rtvi,ki->rktv", parts, prior.H) / 2
    return scores


def choose(scores, slot, state, use):
    if (
        scores.shape != (6, 4, 128, 2)
        or not (abs(scores) <= 1 + 1e-12).all()
        or state.shape != prior.prev.PATH
        or use.shape != state.shape
        or not np.isin(state, range(4)).all()
        or not np.isin(use, (0, 1)).all()
        or slot.shape != (128,)
        or not np.isin(slot, range(16)).all()
    ):
        raise ValueError("Invalid reader inputs")
    stable = abs(_vote(scores).sum(0)) == 6
    fixed = state.reshape(-1, 16)[:, slot]
    enabled = use.reshape(-1, 16)[:, slot, None].astype(bool)
    agree = stable[fixed, np.arange(128)]
    actions = np.stack((enabled & ~agree, enabled & agree)).astype(np.int8)
    return stable, actions


def ballots(raw, trace, actions, fixed):
    # The two decisions are display-local and may select different forwards.
    row = np.arange(128)[:, None]
    view = np.arange(2)
    orientation = 5 + fixed[..., None]
    margin = raw["logits"].astype(float) @ np.array([1, -1])

    def paired(v):
        return v[..., 0] - v[..., 1]

    def internal(k):
        return _vote(paired(margin[orientation + 4 * actions[k], row, view]))

    main = actions[1]
    d = trace["drop"][5 + fixed, np.arange(128)]

    def select(x):
        return x[orientation, row, view]

    e = paired(select(trace["case"][..., 0])) * (1 - abs(d)) / 2
    m = paired(select(trace["learned"].mean(-1)) * main) / 2
    r = paired(select(trace["extra"][..., 0]) * main) / 2
    votes = np.empty((*fixed.shape, 245), dtype=np.int8)
    votes[..., 0] = internal(1)
    off = paired(margin[0])
    i = 1
    for a, b in ((d, e), (d + e, m), (d + e, r)):
        for g, h in prior.prev.gain.PAIRS:
            votes[..., i] = _vote(off + g * a + h * b)
            i += 1
    votes[..., 244] = _vote(d + e)
    return internal(0), votes


def evaluate(data, raw, f, subsets):
    slot = data["index"][:, :2] @ [2, 1]
    readers = np.vstack((raw["reader"], subsets))
    scores = directions(data, raw["hidden"], readers)
    stable, actions = choose(scores, slot, f["state"], f["use"])
    trace = prior.read(data, raw["hidden"], raw["reader"])
    np.testing.assert_allclose(
        scores[0], trace["learned"][5:9].mean(-1), rtol=0, atol=1e-10
    )
    small, votes = ballots(raw, trace, actions, f["state"].reshape(-1, 16)[:, slot])
    return {
        "scores": scores,
        "stable": stable,
        "actions": actions,
        "small": small,
        "votes": votes,
        "subsets": subsets,
        "ordinaryProjection": trace["part"][5].mean(-1),
    }


def package(records, names):
    if len(records) != len(names) or len(set(names)) != len(names):
        raise ValueError("Invalid model list")
    return {
        **{k: np.stack([r[k] for r in records]) for k in records[0] if k != "subsets"},
        **{
            "subsets" + name: r["subsets"]
            for name, r in zip(names, records, strict=True)
        },
    }


def report():
    data, _, _, raws = prior.inputs()
    f = io.load(prior.DEST, PINS[7303])
    records = [evaluate(data, raw, f, weights(j)) for j, raw in enumerate(raws)]
    return {
        "run": 7306,
        "registration": REG,
        "sources": [PINS[i] for i in SOURCES],
        "layout": "Full and five omitted-panel directions. Complementary and main display choices. Original comparison methods from R7303 and 244 directly matched methods.",
    }, {
        **package(records, prior.src.MODELS),
        "old": f["raw"],
        **{k: f[k] for k in ("stages", "calls", "use", "passed")},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
