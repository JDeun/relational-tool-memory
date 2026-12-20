"""R6281. Replay latest-record damage and isolate the language and trust limits."""

import numpy as np
import rtm_repair_stream_check as check
import rtm_repair_stream_detail as detail

policy = detail.policy
data = detail.data
io = data.io
PINS = detail.PINS
DEST = data.file(6281, "damage")


def choices(topic, links, episode):
    return topic[..., None, None] ^ np.where(
        episode[..., None, None, :], links[:, 0, None], links[:, 1, None]
    )


def report():
    a = io.load(data.DEST, PINS[6271])
    p = io.load(policy.DEST, PINS[6277])
    t = io.load(policy.train.DEST, PINS[6274])
    y = io.load(detail.score.DEST, PINS[6279])
    clean = p["choice"][:, :, 0]
    damaged = clean[..., np.arange(64) ^ 1]
    restored = damaged[..., np.arange(64) ^ 1]
    np.testing.assert_array_equal(clean, restored)
    np.testing.assert_array_equal(
        t["damaged"][:, :, -1], t["probability"][:, 0][:, np.arange(64) ^ 1]
    )
    topic = y["topic"]
    links = a["cases"]
    law = y["law"]
    raw = p["choice"][:, :, 4, :, 0, 0]
    trust = t["probability"][:, 0] >= 0.5
    best = law[:, :, 1] >= law[:, :, 0]
    # Each oracle has privileged information, never passed to the learner.
    perfect_topic = choices(np.broadcast_to(topic, raw.shape), links, trust)
    perfect_credit = choices(raw[:, :, None, :], links, best)
    oracle = choices(topic, links, best)
    scores = check.expected(
        topic, links, np.stack([clean, damaged, restored, perfect_topic]), law
    )
    credit = check.expected(topic, links, perfect_credit, law)
    both = check.expected(topic, links, oracle, law)
    return {
        "run": 6281,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6271, 6274, 6277, 6279)],
        "layout": "Clean, reversed newest bit, corrected and true-language with learned trust. Credit oracle keeps frozen language but sees each world law. Oracle rows choose with a specific law and columns are actual worlds. Diagonal for same law.",
    }, {
        "scores": scores.mean((-3, -2)),
        "credit": credit.mean((-3, -2)),
        "both": both.mean((-3, -2)),
        "semantic": raw == topic,
        "changed": (clean != damaged).sum((-3, -2, -1)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
