"""R6290. Score committed inspections against paired recorded tool outputs."""

import numpy as np
import rtm_repair_center_policy as policy
import rtm_repair_notice_probe as first
import rtm_repair_stream_probe as second

data = policy.data
io = data.io
PINS = policy.PINS
DEST = data.file(6290, "score")
LOCK = "2dd7c119e7d88390da733fd5b3b1cc0286e50d4b"


def topics(a):
    fresh = data.text.FRESH
    table = {
        data.format_note(f, fresh[f][j][k])[0]: (f, j, k)
        for f, j, k in np.ndindex(6, 2, 4)
    }
    if len(table) != 48 or set(a["current"][:, 0]) != set(table):
        raise ValueError("Invalid topic lookup")
    family, topic, phrase = np.asarray([table[p] for p in a["current"][:, 0]]).T
    np.testing.assert_array_equal(family, a["family"])
    return topic, phrase


def replay(cases, book, receipts, target):
    valid = np.empty((6, 2, 4, 4), bool)
    for f, j, i, k in np.ndindex(6, 2, 4, 4):
        guess = first.decode(cases[i], j, receipts[f, j, k], book[f, j])
        outputs = target[f, np.arange(2), guess, 1]
        valid[f, j, i, k] = np.array_equal(
            outputs, target[f, np.arange(2), cases[k], 1]
        )
    return valid


def criteria(hits, pooled, tools):
    checks = np.stack(
        [
            hits[:, :, 0] - hits[:, :, 1] >= 2,
            pooled[:, :, 0] - pooled[:, :, 1] >= 0.01,
            (tools[:, :, 0] - tools[:, :, 1]).min(-1) >= -0.03,
            pooled[:, :, 0] - pooled[:, :, 2] >= 0.03,
            pooled[:, :, 0] - pooled[:, :, 3:].max(-1) >= 0.01,
            (tools[:, :, 0] - tools[:, :, 3:].max(2)).min(-1) >= -0.02,
        ],
        -1,
    )
    return checks, checks[:, :, :3].all(-1), checks.all(-1)


def report():
    a = io.load(data.DEST, PINS[6283])
    x = io.load(policy.DEST, PINS[6289])
    cases = io.load(data.stream.DEST, PINS[6271])["cases"]
    np.testing.assert_array_equal(cases, io.load(data.notice.DEST, PINS[6254])["cases"])
    topic, phrase = topics(a)
    p = io.load(first.DEST, PINS[6258])
    q = io.load(second.DEST, PINS[6278])
    z = io.load(policy.cal.first.DEST, PINS[6259])
    y = io.load(policy.cal.second.DEST, PINS[6279])
    receipts = np.concatenate([p["receipts"][3:], q["receipts"]])
    book = np.concatenate([p["book"][3:], q["book"][3:]])
    target = np.concatenate([z["target"][3:], y["target"]])
    valid = replay(cases, book, receipts, target)
    outcomes = valid[a["family"][:, None, None], x["choice"]]
    w = policy.cal.second.mix(topic, cases)
    law = y["law"]
    branch = np.einsum("msanlhik,nlwik->msanlhw", outcomes, w, optimize=True)
    success = np.einsum("msanlhw,ehw->msanle", branch, law, optimize=True)
    pooled = success.mean((3, 4, 5))
    tools = np.stack(
        [success[:, :, :, a["family"] == f].mean((3, 4, 5)) for f in range(6)], -1
    )
    correct = (x["semantic"] < 0) == topic
    hits = correct.sum(-1)
    style = np.stack(
        [correct[..., phrase < 2].sum(-1), correct[..., phrase >= 2].sum(-1)], -1
    )
    checks, passed, distinct = criteria(hits, pooled, tools)
    different = (x["choice"] != x["choice"][:, :, :1]).sum((3, 4, 5))
    return {
        "run": 6290,
        "registration": data.REG,
        "lock": LOCK,
        "sources": [PINS[i] for i in (6254, 6258, 6259, 6271, 6278, 6279, 6283, 6289)],
        "arms": policy.ARMS,
        "models": policy.cal.policy.NAMES,
        "layout": "Success by model, seed, arm, notice, linkage and world. Paired tool calls replayed from the first and second studies. Style counts split indirect and contrastive. Differences from centered intervention counted on uniform decision grid. Checks in order of registration, first three for adoption and all six for distinct advantage.",
    }, {
        "topic": topic,
        "phrase": phrase,
        "cases": cases,
        "valid": valid,
        "law": law,
        "success": success,
        "pooled": pooled,
        "tools": tools,
        "hits": hits,
        "style": style,
        "different": different,
        "checks": checks,
        "passed": passed,
        "distinct": distinct,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
