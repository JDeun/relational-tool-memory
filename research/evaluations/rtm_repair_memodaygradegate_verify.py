"""R9532. Recompute graded contrasts, both SQL policies and paired intervals."""

import numpy as np
import rtm_repair_memodayearlygate_data as early
import rtm_repair_memodayearlygate_verify as baseline
import rtm_repair_memodayledger_verify as ledger
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailgate_fit as detector
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwinnative_audit import close, decisions, eq, intervals


def replay(bank):
    for k, v in generate(history.read(9329)["route"], 952801).items():
        eq(bank[k], v)
    old = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(old.sum((1, 3)) >= 32, 1, -1))
    rng = np.random.default_rng(9501001)
    eq(
        bank["schedule"],
        np.stack([rng.permutation(4) for _ in range(512 * 8)]).reshape(512, 2, 4, 4),
    )
    eq(bank["ns"].shape, (512, 2, 4, 4, 2))
    if min(bank["ns"].min(), bank["pages"].min()) <= 0:
        raise ValueError("Missing ledger measurement")
    _, table = ledger.enumerate_paths()
    ledger.replay(bank, bank, table)


def reconstruct(reference, margin):
    """Use R9523's independently checked open route including its fallback."""
    eq(reference.shape, (10, 9, 16, 16))
    eq(margin.shape, (16, 16))
    q = np.maximum(0, np.minimum(1, 0.5 + 0.5 * margin))
    a = reference[2, 4]
    out = np.empty_like(reference)
    out[1] = reference[0]
    out[2] = a
    out[5:7] = reference[5:7]
    # The open route already substitutes a when its raw contrast vanishes.
    # Mixing that value with a again leaves the fallback unchanged.
    for k in range(9):
        for arm, src in ((0, 7), (3, 5), (4, 6), (7, 7)):
            delta = (
                reference[src, k] if src == 7 else reference[src, k] - reference[src, 4]
            )
            w = 0.5 if arm == 7 else q
            out[arm, k] = np.where((delta == 0) | (k == 4), a, a + w * (delta - a))
    out[8] = out[0, ::-1]
    out[9] = out[0]
    return q, out


def check_policy(policy):
    eq(policy["scores"].shape, (2, 10, 9, 16, 16))
    eq(policy["weight"].shape, (2, 16, 16))
    original = early.read(9523)
    fitted, gate = pair.read(9486), detector.read(9497)
    errors = []
    for i in range(2):
        baseline.check_policy(
            early.read(9521 + i), heads(fitted, i), heads(gate, i), original, i
        )
        q, expected = reconstruct(original["scores"][i], original["margin"][i])
        eq(policy["weight"][i], q)
        scores = policy["scores"][i]
        np.testing.assert_allclose(scores, expected, atol=1e-9, rtol=0, equal_nan=False)
        eq(scores > 0, expected > 0)
        errors.append(np.max(np.abs(scores - expected)))
    return np.asarray(errors)


def check_primary(s, hooks):
    win = (
        (s["gain"][:, 0, 0] >= 8)
        & (s["ci"][:, 0, 0, :, 0] > 0)
        & (s["gain"][:, 0, 1] >= -1)
    )
    valid = hooks & s["restored"]
    eq(s["improved"], valid & win[:, 1])
    eq(s["superior"], valid & win[:, 1:].all(-1))


def ledger_counts(facts, scores, old, truth, tick):
    """Use signed products for both report sides, then gather each site's choice."""
    n = len(old)
    eq(tick.shape, (n, 2, 4, 4, 32))
    products = np.einsum(
        "matci,cis->matcs", np.where(scores > 0, 1, -1), 2 * facts.astype(np.int16) - 1
    )
    table = (16 + products) // 2
    hits = np.zeros((2, 4, 10, n, 2, 4), np.int16)
    context = np.zeros((2, 4, 10, n, 16))
    which = (truth < 0).astype(int)
    for site in range(32):
        ctx = site % 16
        # Select the old direction regardless of the observation policy for arm 9.
        level = tick[..., site]
        side = which[:, :, None, None, site]
        row = table[:, :, :, ctx]
        data = row[:, :, level, side]
        data[:, 9] = row[:, 9, 4 + 4 * old[:, None, None, None, site], side]
        # model,arm,history,twin,phase,policy -> model,policy,arm,history,twin,phase
        value = np.moveaxis(data, -1, 1)
        hits += value
        context[..., ctx] += value[..., 1].mean(-1)
    return hits, context


def check_ledger(bank, facts, scores, s, hooks):
    old = bank["old"]
    level = 4 + 4 * old[:, None, None, None, :] * (1 - 2 * bank["prob"])
    tick = np.rint(level).astype(np.intp)
    eq(s["tick"], tick)
    eq(tick[:, :, :2], tick[:, :, 2:])
    hits, context = ledger_counts(facts, scores, old, bank["truth"], tick)
    eq(s["hits"], hits)
    eq(hits[..., :2], hits[..., 2:])
    eq(s["restored"], True)
    eq(s["context"], context)
    eq(s["mean"], hits[..., 1].mean((-1, -2)))
    delta = context[:, 0] - context[:, 3]
    eq(s["gain"], delta.sum(-1).mean(-1))
    rng = np.random.default_rng(946101)

    def draw(n):
        samples = rng.integers(n, size=(4096, n))
        return np.stack([np.bincount(row, minlength=n) for row in samples]).astype(
            float
        )

    hist, ctx = draw(512), draw(16)
    for i, a in np.ndindex(2, 10):
        draws = ((hist @ delta[i, a]) * ctx).sum(1) / 512
        close(s["ci"][i, a], np.percentile(draws, [2.5, 97.5]))
    eq(
        s["transferred"],
        hooks[:, None] & s["restored"] & (s["gain"] >= 1) & (s["ci"][..., 0] > 0),
    )


def report():
    import rtm_repair_memodaygradegate_measure as m

    index = early.read(9518)["index"]
    facts = _labels(index, 951801).reshape(16, 16, 2)
    bank = early.read(9519)
    baseline.replay(bank)
    hooks = early.read(9525)["hooks"]
    trusted, policy, s, trans = map(m.read, range(9528, 9532))
    replay(trusted)
    errors = check_policy(policy)
    decisions(index, bank, bank, policy["scores"], s)
    intervals(s)
    check_primary(s, hooks)
    check_ledger(trusted, facts, policy["scores"], trans, hooks)
    return {
        "run": 9532,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (
                9329,
                9486,
                9497,
                9518,
                9519,
                9521,
                9522,
                9523,
                9525,
                9528,
                9529,
                9530,
                9531,
            )
        ],
        "layout": "Regenerated cache and ledger histories, SQL action and posterior audits, open-route reconstruction, graded scores and decisions, two-way paired intervals, restoration and adoption criteria.",
    }, {
        "reproduced": np.asarray(True),
        "hooks": hooks,
        "scoreError": errors,
        "improved": s["improved"],
        "superior": s["superior"],
        "transferred": trans["transferred"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaygradegate_measure as m

    m.io.save(m.file(9532, "verify"), *report())
