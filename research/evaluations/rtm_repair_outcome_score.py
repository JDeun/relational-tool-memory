"""R6809. Recover hidden expected rewards only after freezing all seven readers."""

import json

import numpy as np
import rtm_repair_centered_traces as audit
import rtm_repair_outcome_stream as stream

src = stream.src
io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6809, "score")
COMMIT = "2820fd5ae985553de3f8df444e4000620186e836"
LOCK = "10dcb511326c5380c30eb0ee688ce94dc4781f5ac4dd005b34bc4fc0489bf711"


def history_error(bank):
    h = bank["history"].sum(-1, dtype=np.float64)
    pr = 0.61375 + 0.21375 * bank["action"][..., None] * h * np.array([1.0, -1.0])
    joint = np.where(bank["bit"][..., None], pr, 1 - pr).prod(axis=(-3, -2))
    check = joint[..., 0] / joint.sum(-1)
    np.testing.assert_allclose(check, bank["p"], atol=1e-12, rtol=0)
    return np.abs(check - bank["p"])


def input_error(public):
    dist = io.load(stream.sim.mass.DEST, PINS[6441])
    v = io.load(stream.sim.mass.previous.score.channel.DEST, PINS[6412])
    errors = []
    for i, seed in enumerate(stream.SEEDS[:2]):
        env = stream.sim.simulate(dist, v["reverse"], seed=seed)
        s, r = public["selected"][i], public["reply"][i]
        np.testing.assert_array_equal(s[0], s[1])
        np.testing.assert_array_equal(s[0], np.where(env["offered"], env["coin"], -1))
        for k in (0, 1):
            hit = s == k
            np.testing.assert_array_equal(r[hit], env["damage"][[2, 4], ..., k][hit])
        np.testing.assert_array_equal(s < 0, r < 0)
        weight = audit.reconstruct(s, r)
        z = v["part"][env["observed"][[2, 4]]].sum(-1) * weight
        estimates = np.stack([public[k][i] for k in ("x", "y")], axis=-1)
        np.testing.assert_allclose(z, estimates, atol=1e-12, rtol=0)
        errors.append(np.abs(z - estimates).max())
    return np.asarray(errors)


def grade(choice, edge):
    if (
        choice.ndim != 8
        or choice.shape[-1] != 720
        or edge.shape != (choice.shape[0], choice.shape[3], *choice.shape[5:])
        or not np.isin(choice, [-1, 0, 1]).all()
        or not np.isfinite(edge).all()
        or (abs(edge) > 1 + 1e-12).any()
    ):
        raise ValueError("Expected decisions and shared signed rewards over 720 steps")
    advantage = choice * edge[:, None, None, :, None].astype(np.float64)
    return 0.61375 + 0.21375 * advantage.reshape(*choice.shape[:-1], 3, 240).mean(-1)


def report():
    ff = src.file(6808, "policy")
    policy = io.load(ff, LOCK)
    if PINS[6808] != LOCK or json.loads(ff.read_text())["sources"] != [
        PINS[6806],
        PINS[6807],
    ]:
        raise ValueError("Unexpected decision inputs")
    public = io.load(stream.DEST, PINS[6807])
    regenerated, edge = stream.generate()
    if set(public) != set(regenerated):
        raise ValueError("Unexpected observation fields")
    for k in public:
        np.testing.assert_array_equal(regenerated[k], public[k])
    edge = edge.astype(np.float64)
    out = {
        "edge": edge,
        "historyError": history_error(io.load(src.DEST, PINS[6806])),
        "sourceError": input_error(public),
    }
    for name in ("choice", "badChoice", "fixedChoice"):
        key = {"choice": "path", "badChoice": "badPath", "fixedChoice": "fixedPath"}[
            name
        ]
        out[key] = grade(policy[name], edge)
    np.testing.assert_array_equal(out["path"], out["fixedPath"])
    out["trust"] = (
        policy["trust"]
        .reshape(2, 2, 4, 2, 2, 16, 3, 240, 3)
        .mean((3, 4, 5, 7), dtype=np.float64)
    )
    return {
        "run": 6809,
        "registration": REG,
        "sources": [PINS[n] for n in (*stream.SOURCES, 6807, 6808)],
        "commit": COMMIT,
        "freeze": LOCK,
        "readers": src.READERS,
        "scenarios": src.SCENARIOS,
        "layout": "Shared utility by panel, scenario, population, path and time. Expected success by panel, model, reader, scenario, damage, population, path and 240-step period. Mean trust by panel, model, scenario, period and hypothesis. History and signed signal checks are independent of replaying the policy.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
