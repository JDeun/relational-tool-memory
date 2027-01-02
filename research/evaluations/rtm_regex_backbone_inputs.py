"""R5789. Evidence before the contested record, with development-only labels."""

import numpy as np
import rtm_regex_shared_score as previous
from rtm_carry_online_budget_confirmation_source_frontier import store_results

plan = previous.plan
data = plan.data
REG = "ca6d7fa509361910152cd8b4b0956c09e4e45f80"
DEST = previous.DEST.with_name("rtm-autoresearch-5789-regex-inputs.json")
SIZES = (8192, 2048, 2048, 2048)
TIMES = (0, 7, 15, 23, 29, 30, 31, 32)
KEYS = ("run", "registration", "seeds", "source", "tool", "policy", "sizes", "times")


def histories(codes):
    rng = np.random.default_rng(578901)
    records = data.observe(rng, data.schedule(rng, 2048), codes)
    records = records[rng.permutation(len(records))]
    rng = np.random.default_rng(578902)
    x = data.observe(rng, plan.m.new_schedule(rng, plan.m.N)[:, :31], codes)
    past = rng.integers(8, size=len(x))
    other = (past + rng.integers(1, 8, size=len(x))) % 8
    order = rng.permutation(len(x))
    reports = np.column_stack([other, past])[order]
    reply = codes[reports]
    difference = reply[:, 0] != reply[:, 1]
    if not difference.any(-1).all():
        raise ValueError("Conflicting reports must be distinguishable")
    query = difference.argmax(-1)
    check = reply[np.arange(len(x)), :, query]
    return (
        records[:, :31].copy(),
        records[:, 31:, 8].copy(),
        x[order],
        reports,
        query,
        check,
    )


def revision(x, codes):
    ledger = x.copy()
    original = ledger[:, -1].copy()
    position = (original[:, None, :4] == codes).all(-1)
    if not (position.sum(-1) == 1).all():
        raise ValueError("Unknown signature")
    alternate = (position.argmax(1) + original[:, 8]) % 8
    ledger[:, -1, 4:8] = codes[alternate]
    ledger[:, -1, 8] ^= 1
    broken = ledger.copy()
    ledger[:, -1] = original
    return broken, ledger


def encode(x, theta, mass):
    bits = x[:, :, 8].astype(float)
    posterior = plan.m.responsibilities(bits, theta[:, :31], mass)
    states = 2 * np.column_stack([bits[:, -8:], posterior @ theta[:, TIMES]]) - 1
    base = plan.branch_prob(posterior, theta[:, 31], theta[:, 32])
    return states, base


def report():
    tool = data.base.pred.locked(plan.pred.regex.DEST, plan.pred.TOOL)
    source = data.base.pred.locked(plan.m.DEST, plan.pred.source.HASH)
    prior = data.base.pred.locked(previous.shared.DEST, previous.SHA)
    train, labels, x, reports, query, expected = histories(tool["old"])
    broken, restored = revision(x, tool["old"])
    assert np.array_equal(restored, x)
    rows = np.concatenate([train, x, broken, restored])
    seen = plan.m.exp.unique_rows(rows[:10240])
    assert len(seen) == 10240 and not seen & plan.m.exp.unique_rows(prior["x"])

    # Signatures have more entropy than the 31 equality bits used in inference.
    def bits(a):
        return set(map(bytes, np.packbits(a[:, :, 8], axis=-1)))

    train_bits = bits(train)
    reused = sum(bytes(r) in train_bits for r in np.packbits(x[:, :, 8], axis=-1))
    pairs = [
        encode(rows, t[1], w[1])
        for t, w in zip(source["component"], source["mixture"], strict=True)
    ]
    states, base = map(np.stack, zip(*pairs, strict=True))
    controls = plan.estimates(rows, source)
    np.testing.assert_allclose(controls[:, 0], base, rtol=0, atol=1e-12)
    for a in (states, base):
        np.testing.assert_array_equal(a[:, 8192:10240], a[:, -2048:])
    questions = [previous.shared.question(j, "Garnet") for j in range(4)]
    return (
        {
            "run": 5789,
            "registration": REG,
            "seeds": plan.m.SEEDS,
            "source": plan.pred.source.HASH,
            "tool": plan.pred.TOOL,
            "policy": previous.SHA,
            "sizes": SIZES,
            "times": TIMES,
            "distinctLedgers": len(seen),
            "distinctTestBitPatterns": len(bits(x)),
            "trainingPatternHits": reused,
            "labelCounts": np.bincount(labels[:, 0]).tolist(),
            "axes": "x=train,clean,corrupt,replayed; states=seed,row,[eight signs,eight centered probabilities]; base=seed,row,[p32,p33 if changed,p33 if retained]; labels=development only; controls=seed,[prefix,joint,known49,hmm],row,conditional",
        },
        {
            "x": rows,
            "labels": labels,
            "states": states,
            "base": base,
            "controls": controls,
            "reports": reports,
            "query": query,
            "expected": expected,
            "questions": questions,
            "c2": prior["c2"],
            "c3": prior["c3"],
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
