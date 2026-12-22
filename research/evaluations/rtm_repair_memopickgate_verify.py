"""R7851. Replay the three-way selector and score forced-path mixtures."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memowhichside_verify import _votes


def _replay(key, r):
    def layer(x, idx, width):
        name = f"internal_weights_{idx}_"
        w = _values(r[name + "weight"], (width, x.shape[-1]))
        b = _values(r[name + "bias"], (width,))
        return x @ w.T + b

    old, new, joint = np.moveaxis(key.reshape(-1, 3, 19), 1, 0)
    features = np.hstack(
        [abs(old), abs(new), abs(joint), old * new, old * joint, new * joint]
    )
    hidden = np.tanh(layer(features, 0, 16))
    logits = layer(hidden, 2, 3)
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    return probabilities.reshape(64, 2, 2, 2, 2, 3)


def _gate(key, r):
    recorded = _values(r["gate"], (64, 2, 2, 2, 2, 4, 3))[..., 0, :]
    np.testing.assert_allclose(recorded, _replay(key, r), rtol=0, atol=1e-5)
    if (recorded < 0).any():
        raise ValueError("Negative gate probability")
    # Preserve exact equality of the original selector weights, including
    # any ties not reproduced by a different matrix multiplication kernel.
    pair = recorded.sum(axis=-2)
    return pair / pair.sum(axis=-1, keepdims=True)


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    key = _values(d["testKey"], (64, 2, 2, 2, 2, 3, 19))
    gate = np.stack([_gate(key, r) for r in raw])
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 11))
    fixed = votes[..., 5:8]
    winners = gate == gate.max(-1, keepdims=True)
    hard = (fixed * winners).sum(-1) / winners.sum(-1)
    soft = np.einsum("...i,...i->...", gate, fixed)
    extra = np.stack((hard, soft), axis=-1)
    return gate, extra


def recount(runs, votes, gate, extra):
    if np.shape(runs) != (64, 4, 3):
        raise ValueError("Expected H, U, V and Q")
    # Each of the first two tools in every family has one discriminating
    # probe. Sort the pair by that property only after decisions are locked.
    tools = np.flatnonzero(np.arange(64) % 4 < 2)
    rows = np.asarray(runs)[tools, :, 1:].astype(np.int64)
    distinguish = rows[:, 1:3, 0] != rows[:, 1:3, 1]
    np.testing.assert_array_equal(rows[:, 0, 0], rows[:, 0, 1])
    np.testing.assert_array_equal(distinguish.sum(1), 1)
    probes = distinguish.argsort(1)
    choices = np.concatenate((votes, extra), axis=-1)

    def select(array, truth):
        entries = array[:, tools[:, None], probes, truth, truth]
        return entries.reshape(2, 16, 2, 2, -1).mean(2)

    weights = (select(gate, 0) + select(gate, 1)) / 2
    # Equal version weights and half-points for ties. A positive vote
    # favors truth zero and a negative vote favors truth one.
    groups = 0.5 + (select(choices, 0) - select(choices, 1)) / 4
    return {
        "weights": weights,
        "groups": groups,
        "summary": groups.mean(1),
        "weightMean": weights.mean(1),
    }


def verify(d, raw, z, x, y):
    gate, extra = decisions(d, raw, z)
    _check({k: x[k] for k in ("gate", "extra")}, {"gate": gate, "extra": extra})
    metrics = recount(d["runs"], z["vote"], gate, extra)
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memopickgate_policy as p

    sources = (7840, 7841, 7842, 7843, 7849, 7850)
    paths = (
        p.src.file(7840, "data"),
        p.src.file(7841, "qwen"),
        p.src.file(7842, "gemma"),
        p.src.file(7843, "policy"),
        p.file(7849, "policy"),
        p.file(7850, "score"),
    )
    d, q, g, z, x, y = (
        p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True)
    )
    result = verify(d, [q, g], z, x, y)
    meta = {
        "run": 7851,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Recompute internal gates from model parameters, use original display probabilities to preserve ties, then average clean votes by family and probe discrimination.",
    }
    if save:
        p.io.save(p.file(7851, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
