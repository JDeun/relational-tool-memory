"""R9546. Independently replay the SQL history, five selectors and ten paths."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailgate_fit as gate
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayclausegate_verify import routing
from rtm_repair_memodayearlygate_verify import capture, reconstruct
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_audit import project
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwinnative_audit import decisions, eq, intervals


def replay(bank):
    for key, value in generate(history.read(9329)["route"], 954101).items():
        eq(bank[key], value)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    rng = np.random.default_rng(945401)
    eq(
        bank["schedule"].reshape(-1, 5),
        np.stack([rng.permutation(5) for _ in range(512 * 16)]),
    )
    if min(bank["ns"].min(), bank["build"], bank["pages"].min()) <= 0:
        raise ValueError("Invalid SQL timing or storage")
    audit(bank, bank)


def change(endpoints):
    """The sign is that of each absolute prediction, before subtracting a baseline."""
    return (endpoints[0] > 0) != (endpoints[-1] > 0)


def routes(ref, margin, hint, shifted):
    # R9525 reconstructs the open internal path at 7 and the closed path at 2.
    use = np.stack(
        [
            change(shifted),
            (hint > 0) | ((hint == 0) & (margin > 0)),
            margin > 0,
            change(ref[5]),
            change(ref[6]),
        ]
    )
    expected = np.empty_like(ref)
    expected[:3] = np.where(use[:3, None], ref[7], ref[2])
    expected[5:7] = ref[5:7]
    for dst, source, selector in ((3, 5, 3), (4, 6, 4), (7, 6, 1)):
        delta = ref[source] - ref[source, 4]
        expected[dst] = np.where(use[selector] & (delta != 0), delta, ref[2])
    expected[8] = expected[0, ::-1]
    expected[9] = expected[0]
    return use, expected


def check_gates(s, hooks):
    valid = hooks & s["restored"]
    wins = (
        (s["gain"][:, 0, 0] >= 8)
        & (s["ci"][:, 0, 0, :, 0] > 0)
        & (s["gain"][:, 0, 1] >= -1)
    )
    eq(s["improved"], valid & wins[:, 1:3].all(-1))
    eq(s["superior"], valid & wins[:, 1:].all(-1))


def report():
    import rtm_repair_memodaywordshift_data as m

    panel, bank, policy, s = map(m.read, (9540, 9541, 9544, 9545))
    replay(bank)
    index, hint = panel["index"], panel["hint"]
    facts = _labels(index, 954001).reshape(16, 16, 2)
    eq(policy["scores"].shape, (2, 10, 9, 16, 16))
    eq(policy["use"].shape, (2, 5, 16, 16))
    eq(policy["use"].dtype, np.bool_)
    reader, detector = pair.read(9486), gate.read(9497)
    valid, errors, margins = [], [], []
    for i, width in enumerate((1024, 1536)):
        raw, head = m.read(9542 + i), heads(reader, i)
        valid.append(capture(raw, width))
        ref, margin, _ = reconstruct(raw, head, heads(detector, i))
        margins.append(margin)
        shifted = project(raw["shifted"][0, [0, 8]], head, "avgZ")
        use, expected = routes(ref, margin, hint, shifted)
        eq(policy["use"][i], use)
        result = policy["scores"][i]
        np.testing.assert_allclose(result, expected, atol=1e-9, rtol=0, equal_nan=False)
        eq(result > 0, expected > 0)
        errors.append(np.max(np.abs(result - expected)))
    hooks = np.asarray(valid)
    lexical = routing(panel, np.stack(margins), 954001, hint, policy["use"][:, 1])
    accuracy = (policy["use"] == (facts[..., 0] != facts[..., 1])).mean((-1, -2))
    eq(accuracy[:, [2, 1]], lexical)
    eq(s["accuracy"], accuracy)
    decisions(index, bank, bank, policy["scores"], s)
    intervals(s)
    check_gates(s, hooks)
    return {
        "run": 9546,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9486, 9497, *range(9540, 9546))],
        "layout": "Independent SQL replay, endpoint and shifted signs, text overlap, hooks, ten path scores, paired decisions, intervals and acceptance gates.",
    }, {
        "reproduced": np.asarray(True),
        "hooks": hooks,
        "scoreError": np.asarray(errors),
        "accuracy": accuracy,
        "improved": s["improved"],
        "superior": s["superior"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaywordshift_data as m

    m.io.save(m.file(9546, "verify"), *report())
