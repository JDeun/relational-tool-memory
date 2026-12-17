"""R1149. Audit one likelihood orientation before the next environment."""

import numpy as np
import rtm_age_stream_score as stream
import torch

study, test = stream.study, stream.test
PATH = test.root / "rtm-autoresearch-1149-choices.json.gz"
NODES, PRIOR = study.NODES, study.WEIGHTS


def evidence(bf):
    assert np.isfinite(bf).all() and np.all(bf > 0)
    v = np.stack((np.ones_like(bf), bf), -1)
    return v / v.sum(-1, keepdims=True)


def replay(w, x):
    x = np.asarray(x)
    assert x.shape[-1] == 2 and np.min(x) >= 0
    assert np.all(abs(x.sum(-1) - 1) < 1e-12)
    w = np.broadcast_to(w, (*x.shape[:-2], len(PRIOR)))
    mass = np.zeros(x.shape[:-2])
    history = []
    for z in np.moveaxis(x, -2, 0):
        a, b = np.moveaxis(z, -1, 0)
        history.append((w * NODES).sum(-1))
        w = w * (a[..., None] * (1 - NODES) + b[..., None] * NODES)
        c = w.sum(-1)
        mass += np.log(c)
        w = 15 / 16 * w / c[..., None] + PRIOR / 16
    return w, mass, np.stack(history, axis=-1)


def hypotheses(x):
    i = np.eye(x.shape[-2], dtype=bool)
    return np.where(i[..., None], x[..., None, :, ::-1], x[..., None, :, :])


def ties(x):
    yes = x >= x.max(-1, keepdims=True) - 1e-12
    return yes / yes.sum(-1, keepdims=True)


def choose(w, records):
    assert records.shape[-2:] == (16, 2)
    current = replay(w, records)[0]
    post, ll, _ = replay(w, hypotheses(records))
    p = np.exp(ll - ll.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    m = (post * NODES).sum(-1)
    avg = (p * m).sum(-1, keepdims=True)
    diff = m - (current * NODES).sum(-1, keepdims=True)
    v = p * (m - avg) ** 2 / (1 - p)
    assert np.isfinite(v).all()
    choices = {
        "variance": ties(v),
        "likely": ties(p),
        "magnitude": ties(abs(diff)),
        "expected": ties(p * diff**2),
        "recent": np.broadcast_to(np.eye(16)[-1], p.shape),
        "uniform": np.full_like(p, 1 / 16),
    }
    return {"prob": p, "next": m, "variance": v, "choices": choices}


def blocks(doc):
    z = evidence(np.asarray(doc["evidence"]))
    for plan in doc["plans"]:
        order = np.asarray(plan["layouts"]["blocked"]["order"])
        x = z[np.asarray(plan["take"])[order]]
        state = PRIOR
        for begin in range(0, 128, 32):
            first = x[begin : begin + 16]
            later = x[begin + 16 : begin + 32]
            yield plan, begin, state, first, later, order[begin + 16 : begin + 32]
            state = replay(state, x[begin : begin + 32])[0]


def prepare():
    doc = stream.verified(None, stream.DIRECT)
    rows = []
    for plan, start, w, first, _, _ in blocks(doc):
        damaged = hypotheses(first)
        out = choose(w, damaged)
        assert np.array_equal(
            hypotheses(damaged)[np.arange(16), np.arange(16)],
            np.broadcast_to(first, damaged.shape),
        )
        ref = replay(w, first)[0]
        expected = out["next"].diagonal()
        np.testing.assert_allclose(expected, ref @ NODES, rtol=0, atol=1e-12)
        rows.append(
            {
                "seed": plan["seed"],
                "start": start,
                "choices": {k: v.tolist() for k, v in out["choices"].items()},
                "prob": out["prob"].tolist(),
                "next": out["next"].tolist(),
                "variance": out["variance"].tolist(),
            }
        )
    assert len(rows) == 128
    return {"run": 1149, "source": stream.DIRECT, "trials": 2048, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc))
