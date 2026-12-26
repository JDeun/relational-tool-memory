"""R1345. Require fresh evidence after trust in a suspended record rises."""

import numpy as np
import rtm_trust_blind_record_score as old

study, b = old.study, old.b
LOCK = "74b61dd0b51a6ddd7a502163f18df74aedb54d8fde7d1b43f4c93d8c25f36fd7"
PATH = old.trial.trial.root / "rtm-autoresearch-1345-readmit.json.gz"
MODES = ("immediate", "next", "positive", "double", "never")
PRIMARY = "positive"


def schedule(q, delta, mode):
    assert mode in MODES and q.shape == delta.shape and q.ndim == 1
    state = False
    start = None
    w = q.copy()
    events = []
    log = np.cumsum(delta)
    for i, x in enumerate(q):
        if not state and x <= 0.2:
            state = True
            events.append([i, None])
        if not state:
            continue
        if x < 0.8:
            start = None
        elif start is None:
            start = i
        if start is not None and (
            mode == "immediate"
            or (
                i > start
                and (
                    mode == "next"
                    or (mode == "positive" and delta[i] > 1e-12)
                    or (mode == "double" and log[i] - log[start] >= np.log(2.0))
                )
            )
        ):
            state = False
            events[-1][1] = i
            start = None
        else:
            w[i] = min(x, 0.2)
    return w, events


def prepare():
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == LOCK
    delta = np.array(doc["delta"])
    q = study.policies(delta)[study.PRIMARY]
    assert q.shape == (8, 32, 64)
    np.testing.assert_array_equal(q, doc["weight"])
    on, off = (np.array(doc["predictions"][k]) for k in ("force", "ignore"))
    modes = {}
    for mode in MODES:
        weights, events = zip(
            *(
                schedule(a, d, mode)
                for a, d in zip(q.reshape(-1, 64), delta.reshape(-1, 64), strict=True)
            ),
            strict=True,
        )
        w = np.stack(weights).reshape(q.shape)
        assert np.all(w <= q) and np.all(w >= 0)
        for stream, rows in zip(w.reshape(-1, 64), events, strict=True):
            for i, end in rows:
                assert stream[i:end].max() <= 0.2
                if end is not None:
                    assert stream[end] >= 0.8
        modes[mode] = {
            "events": list(events),
            "weights": w.tolist(),
            "predictions": (on * w + off * (1 - w)).tolist(),
        }
    return {"run": 1345, "source": LOCK, "modes": modes}


if __name__ == "__main__":
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(study.digest(doc))
    for name, z in doc["modes"].items():
        print(name, sum(any(t is not None for _, t in row) for row in z["events"]))
