"""R6540. Grade precommitted decisions with the original undamaged histories."""

import numpy as np
import rtm_repair_drift_policy as policy

io = policy.io
PINS = policy.PINS
data = policy.data
stream = policy.stream
DEST = data.file(6540, "score")
FREEZE = "25669414a93e5fcca1f530e55c5ada92e0ed6e18"
CONTRASTS = ("unchanged", "ignore", "lifetime", "random")
ROUTE = policy.HEADS.index("routeHalf")


def keys(a):
    table = {}
    for f, group in enumerate(data.PAIRS):
        for j, pair in enumerate(group):
            for k, note in enumerate(pair):
                prompts = data.base.notice.prompts(f, note, data.base.tools)
                row = data.prior_data.replace(
                    np.array(prompts), data.base.dev.ASK, data.prior_data.EARLY
                )
                table[tuple(row)] = (f, j, k)
    if len(table) != 48 or set(map(tuple, a["current"])) != set(table):
        raise ValueError("Ticket key mismatch")
    f, j, t = np.array([table[tuple(row)] for row in a["current"]]).T
    np.testing.assert_array_equal(f, a["family"])
    np.testing.assert_array_equal(
        data.prior_data.replace(
            a["defer"], data.prior_data.LATE, data.prior_data.EARLY
        ),
        a["current"],
    )
    return t, j % 2, np.argsort(f * 8 + j * 2 + t).reshape(24, 2)


def edge(dist, clean, priority):
    group = np.arange(len(clean))[:, None, None, None]
    mass = dist["mass"][group, clean]
    if mass.min() <= 0:
        raise ValueError("Zero probability")
    signed = dist["delta"][group, clean] / mass
    return np.where(priority == 0, signed[..., 0], -signed[..., 1])


def tests(rate):
    # Model, seed, rule, head, scenario, environment group.
    primary = rate[:, :, 0, 0]
    diff = primary[:, :, None] - rate[:, :, 1:, 0]
    strong = (
        diff[:, :, :, 2]
        >= np.array([0.005, 0.001, 0.001, 0.001])[None, None, :, None] - 1e-12
    )
    protect = diff[:, :, 0, 0] >= -0.001 - 1e-12
    stamps = np.concatenate(
        [strong[:, :, :3], protect[:, :, None], strong[:, :, 3:]], 2
    )
    ref = rate[:, :, 0]
    bounds = np.stack(
        [ref[:, :, 1], ref[:, :, policy.EXT].max(2), ref[:, :, policy.MATCH].max(2)], -1
    )
    margins = primary[..., None] - bounds
    required = margins >= np.array([0.03, 0.01, 0.01]) - 1e-12
    return {
        "diff": diff,
        "check": stamps,
        "candidate": np.array(stamps[:, :, :4].all()),
        "select": np.array(strong[:, :, 3].all()),
        "baseline": bounds,
        "margin": margins,
        "gate": required,
        "adopt": np.array(required[:, :, 2].all()),
        "winner": np.stack(
            [ref[:, :, k].argmax(2) + k.start for k in (policy.EXT, policy.MATCH)], -1
        ),
    }


def report():
    a = io.load(data.DEST, PINS[6532])
    z = io.load(stream.DEST, PINS[6535])
    choices = io.load(policy.DEST, PINS[6539])["choice"]
    dist = io.load(stream.mass.DEST, PINS[6441])
    topic, language, pairs = keys(a)
    coeff = edge(dist, z["clean"], topic[z["ticket"]])
    path = (
        0.61375
        + 0.21375 * np.einsum("...gpt,gpt->...gp", choices, coeff) / stream.LENGTH
    )
    rate = path.mean(-1)
    np.testing.assert_array_equal(choices[:, :, 0, 1], choices[:, :, 4, 1])
    return {
        "run": 6540,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6441, 6532, 6535, 6539)],
        "heads": policy.HEADS,
        "contrasts": CONTRASTS,
        "layout": "Model, seed, rule, reader, scenario, population and (path only) trajectory. Check axis 2 gives strong versus unchanged, ignore and lifetime, stable protection versus unchanged, then strong versus random-source. Gates compare recent with off, best independent direct and best fixed reader separately per cell.",
    }, {
        "topic": topic,
        "language": language,
        "pairs": pairs,
        "edge": coeff,
        "path": path,
        "rate": rate,
        **tests(rate),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
