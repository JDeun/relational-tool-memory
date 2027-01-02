"""R6814. Check paired inputs independently before scoring locked hazard policies."""

import json

import numpy as np
import rtm_repair_hazard_stream as src
from rtm_repair_centered_traces import reconstruct

io, PINS, REG, old = src.io, src.PINS, src.REG, src.old
LOCK = "0e517b2684bba1b1d23ac72dce46d43187e698df35bb83676748bc518515b865"
COMMIT = "fa45291511250ea3a4c808d04d1f71ae067ee4f6"
DEST = src.file(6814, "score")


def averages(values, start, stop):
    """Input has panel as first axis and population, path, time as last axes."""
    if (
        values.ndim < 4
        or values.shape[-1] != 720
        or start.shape != (len(values), *values.shape[-3:-1])
        or start.shape != stop.shape
        or any(x.dtype.kind not in "iu" for x in (start, stop))
        or ((start <= 0) | (stop >= 720) | (start >= stop)).any()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Wrong path lengths or change points")
    prefix = np.cumsum(values, axis=-1, dtype=np.float64)
    last = prefix[..., -1]
    shape = (len(start),) + (1,) * (values.ndim - 4) + start.shape[1:]
    a, b = start.reshape(shape), stop.reshape(shape)

    def get(t):
        return np.take_along_axis(prefix, (t - 1)[..., None], axis=-1)[..., 0]

    u, v = get(a), get(b)
    return np.stack(
        (
            u / a,
            (v - u) / (b - a),
            (last - v) / (720 - b),
            last / 720,
            (last - u) / (720 - a),
        ),
        axis=-1,
    )


def grade(choice, edge, start, stop):
    if (
        choice.ndim != 8
        or edge.shape != (len(choice), choice.shape[3], *choice.shape[5:])
        or not np.isin(choice, [-1, 0, 1]).all()
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
    ):
        raise ValueError("Invalid signs or hidden probabilities")
    signed = choice * edge[:, None, None, :, None].astype(np.float64)
    return 0.61375 + 0.21375 * averages(signed, start, stop)


def validate(public, hidden):
    dist = io.load(old.sim.mass.DEST, PINS[6441])
    v = io.load(old.sim.mass.previous.score.channel.DEST, PINS[6412])
    ref = io.load(old.replica.file(6596, "score"), PINS[6596])
    topic, pairs = ref["topic"].astype(int), ref["pairs"]
    partner = np.empty(48, int)
    for j, k in pairs:
        partner[j], partner[k] = k, j
    q = src.focus()
    eq = np.testing.assert_array_equal
    rng = np.random.default_rng(src.SEEDS[4])
    errors = []
    for i in range(2):
        env = old.sim.simulate(dist, v["reverse"], seed=src.SEEDS[i])
        selected, reply = public["selected"][i], public["reply"][i]
        for d, idx in enumerate((2, 4)):
            eq(selected[d], np.where(env["offered"], env["coin"], -1))
            for k in range(2):
                hit = selected[d] == k
                eq(reply[d][hit], env["damage"][idx, ..., k][hit])
        eq(reply < 0, selected < 0)
        weight = reconstruct(selected, reply)
        z = v["part"][env["observed"][[2, 4]]].sum(-1) * weight
        estimates = np.stack((public["x"][i], public["y"][i]), axis=-1)
        np.testing.assert_allclose(z, estimates, atol=1e-12, rtol=0)
        errors.append(abs(z - estimates).max())
        action = rng.choice(np.array([-1, 1], np.int8), size=env["ticket"].shape)
        coin = rng.random(action.shape)
        eq(action, public["action"][i])
        eq(public["ticket"][i], env["ticket"])
        for g, p in np.ndindex(2, 16):
            ix = (i, g, p)
            tick = public["ticket"][ix]
            style = public["style"][ix]
            selected_keys = pairs[hidden["partial"][ix]].ravel()
            moving = np.zeros(720, bool)
            moving[hidden["start"][ix] : hidden["stop"][ix]] = True
            clean = env["clean"][g, p]
            likelihood = dist["delta"][g, clean] / dist["mass"][g, clean]
            for s in range(5):
                change = (
                    np.zeros_like(moving),
                    np.ones_like(moving),
                    moving,
                    moving & np.isin(tick, selected_keys),
                    moving,
                )[s]
                shown = np.where(change & (s != 4), partner[tick], tick)
                eq(public["q"][i, :, s, g, p], q[:, style, shown])
                which = topic[tick] ^ change
                signed = np.where(which == 0, likelihood[:, 0], -likelihood[:, 1])
                eq(hidden["edge"][i, s, g, p], signed)
                eq(
                    public["bit"][i, s, g, p],
                    coin[g, p] < 0.61375 + 0.21375 * action[g, p] * signed,
                )
    return np.asarray(errors)


def report():
    policy = src.file(6813, "policy")
    a = io.load(policy, LOCK)
    if PINS[6813] != LOCK or json.loads(policy.read_text())["sources"] != [
        PINS[6806],
        PINS[6812],
    ]:
        raise ValueError("Unexpected policy sources")
    public = io.load(src.DEST, PINS[6812])
    regenerated, out = src.generate()
    if set(public) != set(regenerated):
        raise ValueError("Reader fields changed")
    for k, v in regenerated.items():
        np.testing.assert_array_equal(v, public[k])
    out["sourceError"] = validate(public, out)
    start, stop = out["start"], out["stop"]
    for key, name in (
        ("choice", "path"),
        ("badChoice", "badPath"),
        ("fixedChoice", "fixedPath"),
    ):
        out[name] = grade(a[key], out["edge"], start, stop)
    np.testing.assert_array_equal(out["path"], out["fixedPath"])
    for key in ("trust", "hazard"):
        v = np.moveaxis(a[key], -1, 2)
        out[key] = averages(v, start, stop).mean((4, 5, 6))
    return {
        "run": 6814,
        "registration": REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (*src.SOURCES, 6812, 6813)],
        "scenarios": src.SCENARIOS,
        "readers": src.READERS,
        "periods": ["before", "during", "after", "whole", "duringAndAfter"],
        "layout": "Start inclusive, stop exclusive by panel, population, path. Partial adds pair. Shared utility adds scenario after panel and ends with time. Path adds model, reader before scenario and damage after scenario and replaces time by period. Trust and hazard average damages, populations and paths with panel, model, state, scenario and period left.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
