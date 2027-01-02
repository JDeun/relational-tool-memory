"""R9089. Recompute the two parallel fits and replay the measured interventions."""

import numpy as np
import rtm_repair_memodaygradwrite_data as data
import rtm_repair_memodaygradwrite_fit as fit
from rtm_repair_memodaytenantflip_policy import direction


def replay(obs, ep, raw):
    eq = np.testing.assert_array_equal
    s = direction(ep)
    eq(raw["direction"], s)
    eq(s[:, 0], -s[:, 1])
    eq(s[0], s[2])
    if (
        np.any(raw["checks"])
        or raw["checks"].shape != (4,)
        or not (raw["latency"] > 0).all()
    ):
        raise ValueError("Model test failed")
    train = raw["train_states"]
    step = fit.solve(obs, train, raw["train_initial"], raw["train_jac"])
    late0 = raw["train_base"] + fit.initial(raw["train_fb"])
    direct = fit.solve(obs, train, late0, np.ones_like(late0))
    np.testing.assert_allclose(step, raw["step"], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(direct, raw["control"], atol=1e-10, rtol=1e-10)
    a = raw["base"].astype(float)
    f = raw["fb"][..., 0].astype(float)
    age = fit.corrected(obs, raw["states"], raw["fb"], step)
    outer = fit.corrected(obs, raw["states"], raw["fb"], direct)

    def select(values):
        return values[(s + 1) // 2, np.arange(64)]

    panels = [
        np.broadcast_to(a, (*s.shape, 4)),
        select(raw["adapted"]),
        select(raw["initial"]),
        a + select(age),
        a + select(outer),
        s[..., None] * f,
        s[..., None] * a,
        s[..., None] * (a + f) / 2,
    ]
    scores = np.stack(panels, axis=1)
    eq(scores[0], scores[2])
    return {
        "scores": scores,
        "pred": (scores > 0).astype(np.int64),
        "direction": s,
        "damage": s[0, 0] != s[1, 0],
    }


def report():
    return {
        "run": 9089,
        "registration": data.REG,
        "arms": data.ARMS,
        "sources": [data.PINS[n] for n in range(9086, 9089)],
        "layout": "Clean, contaminated and corrected assignments replayed through actual precomputed + and - readouts. The third and fourth zero-based controls respectively transfer the internal step and fit an external step.",
    }, replay(*(data.read(n) for n in range(9086, 9089)))


if __name__ == "__main__":
    data.io.save(data.file(9089, "policy"), *report())
