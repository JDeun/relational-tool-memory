"""R6520. Evaluate frozen decisions under independent two-source uncertainty."""

import numpy as np
import rtm_repair_equivariant_policy as policy
from rtm_repair_ordered_conflict import partition
from rtm_repair_ordered_score import conditional, scores

io = policy.io
PINS = policy.PINS
data = policy.data
sample = policy.sample
DEST = data.file(6520, "score")
FREEZE = "18c4af230ecb9376cd5f9d1ec7db6a49efbc75ea"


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


def gates(rate):
    baseline = np.stack(
        [rate[:, :, 1], rate[:, :, policy.EXT].max(2), rate[:, :, policy.MATCH].max(2)],
        -1,
    )
    margin = rate[:, :, 0, :, None] - baseline
    gate = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    return {
        "baseline": baseline,
        "margin": margin,
        "gate": gate,
        "adopt": np.array(gate.all()),
        "winners": np.stack(
            [rate[:, :, s].argmax(2) + s.start for s in (policy.EXT, policy.MATCH)], -1
        ),
    }


def inputs():
    a = io.load(data.DEST, PINS[6513])
    z = io.load(sample.DEST, PINS[6516])
    p = io.load(policy.DEST, PINS[6519])
    dist = io.load(sample.source.DEST, PINS[6441])
    return (
        a,
        z,
        p["choice"].reshape(*p["choice"].shape[:-1], 2, 512, 4),
        conditional(dist, z["eval"]),
    )


def compare(rate, split):
    gain = rate[:, :, 0] - rate[:, :, 2]
    diff = split[:, :, 0] - split[:, :, 2]
    tests = np.stack(
        [
            gain >= 0.001 - 1e-12,
            diff[..., 1] >= 0.001 - 1e-12,
            diff[..., 0] >= -0.001 - 1e-12,
        ],
        -1,
    )
    return {
        "gain": gain,
        "difference": diff,
        "tests": tests,
        "candidate": np.array(tests.all()),
    }


def report():
    a, z, choices, c = inputs()
    topic, lang, pairs = keys(a)
    rate, tickets, draws = scores(choices, topic, c)
    np.testing.assert_allclose(rate[:, :, 1], 0.61375, rtol=0, atol=1e-12)
    v = io.load(sample.source.previous.score.channel.DEST, PINS[6412])
    xy = v["part"][z["eval"]].sum(-1)
    split = partition(choices, topic, c, xy)
    np.testing.assert_allclose(rate, split.mean(-1), atol=1e-12, rtol=0)
    return {
        "run": 6520,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6412, 6441, 6513, 6516, 6519)],
        "heads": policy.HEADS,
        "layout": "Expected joint success by model, seed, reader and population group. Ticket scores insert ticket before group. Split has conflict then agreement. Tests compare overall, agreement and conflict to frozen R6467/68 weights. Comparators use inactive, maximum external and maximum fixed input in each group.",
    }, {
        "topic": topic,
        "language": lang,
        "pairs": pairs,
        "rate": rate,
        "tickets": tickets,
        "draws": draws,
        "split": split,
        **compare(rate, split),
        **gates(rate),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
