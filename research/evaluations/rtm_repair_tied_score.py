"""R6571. Grade the pooled soft write against the locked 3 by 2 panel."""

import numpy as np
import rtm_repair_tied_policy as policy
from rtm_repair_drift_score import edge

io = policy.io
PINS = policy.PINS
data = policy.data
stream = policy.stream
DEST = data.file(6571, "score")
FREEZE = "fea6eca7321d288afc192ff201690d19bfa4d3c9"
ROUTE = policy.HEADS.index("routeHalf")
CORE = (2, 4)


def keys(a, source=data):
    table = {}
    for f, group in enumerate(source.PAIRS):
        for j, pair in enumerate(group):
            for k, note in enumerate(pair):
                prompts = source.base.notice.prompts(f, note, source.base.tools)
                row = source.prior_data.replace(
                    np.array(prompts), source.base.dev.ASK, source.prior_data.EARLY
                )
                table[tuple(row)] = (f, j, k)
    if len(table) != 48 or set(map(tuple, a["current"])) != set(table):
        raise ValueError("Ticket key mismatch")
    f, j, t = np.array([table[tuple(row)] for row in a["current"]]).T
    np.testing.assert_array_equal(f, a["family"])
    np.testing.assert_array_equal(
        source.prior_data.replace(
            a["defer"], source.prior_data.LATE, source.prior_data.EARLY
        ),
        a["current"],
    )
    return t, j % 2, np.argsort(f * 8 + j * 2 + t).reshape(24, 2)


def tests(rate, saving, main=policy.MAIN):
    # Model, seed, write, head, scenario, population.
    primary = rate[:, :, main, 0]
    delta = primary - rate[:, :, 0, 0]
    target = np.array([-0.001, -0.001, 0.001, -0.001, 0.001])[None, None, :, None]
    improve = delta >= target - 1e-12
    protect = delta >= -0.001 - 1e-12
    compact = protect & (saving[:, :, None, None] >= 0.4 - 1e-12)
    comparisons = []
    win = []
    for k in (policy.EXT, policy.MATCH):
        flat = rate[:, :, :, k].reshape(*rate.shape[:2], -1, *rate.shape[-2:])
        comparisons.append(flat.max(2))
        pos = flat.argmax(2)
        arm, head = np.divmod(pos, k.stop - k.start)
        win.append(np.stack([arm, head + k.start], -1))
    baseline = np.stack([rate[:, :, main, 1], *comparisons], -1)
    gap = primary[..., None] - baseline
    gate = gap >= np.array([0.03, 0.01, 0.01]) - 1e-12
    local = np.stack(
        [
            rate[:, :, :, 1],
            *[rate[:, :, :, k].max(3) for k in (policy.EXT, policy.MATCH)],
        ],
        -1,
    )
    local_gap = rate[:, :, :, 0, ..., None] - local
    passes = local_gap >= np.array([0.03, 0.01, 0.01]) - 1e-12
    return {
        "delta": delta,
        "improve": improve,
        "protect": protect,
        "saving": saving,
        "compact": compact,
        "baseline": baseline,
        "winner": np.stack(win, -2),
        "gap": gap,
        "gate": gate,
        "adopt": np.array(gate[:, :, CORE].all()),
        "local": local,
        "localGap": local_gap,
        "localPass": passes,
    }


def report():
    a = io.load(data.DEST, PINS[6563])
    z = io.load(stream.DEST, PINS[6566])
    choices = io.load(policy.DEST, PINS[6570])["choice"]
    dist = io.load(stream.mass.DEST, PINS[6441])
    topic, language, pairs = keys(a)
    coeff = edge(dist, z["clean"], topic[z["ticket"]])
    path = (
        0.61375
        + 0.21375 * np.einsum("...gpt,gpt->...gp", choices, coeff) / stream.LENGTH
    )
    rate = path.mean(-1)
    sizes = []
    for j, name in enumerate(policy.MODELS):
        u = io.load(data.file(6568 + j, "apply-" + name), PINS[6568 + j])
        sizes.append([[x.size for x in u[label + "_matrix"]] for label in policy.ARMS])
    counts = np.array(sizes)
    saving = 1 - counts[:, policy.MAIN] / counts[:, 0]
    return {
        "run": 6571,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6441, 6563, 6566, 6568, 6569, 6570)],
        "heads": policy.HEADS,
        "arms": policy.ARMS,
        "scenarios": stream.SCENARIOS,
        "layout": "Model, seed, write, reader, scenario, population and (for path) trajectory. Delta is sumSoft vs separate. Improve requires +0.001 on strong and irregular and a floor of -0.001 elsewhere. Compact requires floor in every scenario and at least 40% fewer matrix entries. Global gates use off, best direct and best fixed across all writes. Local uses each write's own controls. Adopt checks the primary against global gates in both core conditions.",
    }, {
        "topic": topic,
        "language": language,
        "pairs": pairs,
        "edge": coeff,
        "path": path,
        "rate": rate,
        **tests(rate, saving),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
