"""R9525. Rebuild paired answers, SQL evidence and matched-frequency comparisons."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailgate_fit as gate
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_audit import _endpoints, project
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwinnative_audit import close, decisions, eq, intervals


def replay(bank):
    for key, value in generate(history.read(9329)["route"], 951901).items():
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


def capture(raw, width):
    _endpoints(raw, width)
    eq(raw["shifted"].shape, (2, 9, 64, 4, width))
    eq(raw["shifted"].dtype, np.float32)
    eq(raw["errors"].shape, (16, 8, 2))
    eq(raw["lengths"].shape, (16, 2))
    eq(raw["unbound"].shape, (24, 3))
    if (
        not all(np.isfinite(a).all() for a in raw.values())
        or raw["lengths"].min() <= 0
        or (raw["lengths"][:, 0] > raw["lengths"][:, 1]).any()
        or min(raw["errors"].min(), raw["neutral"]) < 0
    ):
        raise ValueError("Invalid model diagnostics")
    general = raw["unbound"]
    return bool(
        raw["errors"].max() <= 0.001
        and raw["neutral"] == 0
        and all(
            np.array_equal(raw["shifted"][i, 4], raw[key].mean(0))
            for i, key in enumerate(("z", "h"))
        )
        and (general[:, 0] == 0).all()
        and np.array_equal(general[:, 1], general[:, 2])
    )


def reconstruct(raw, head, detector):
    """Use slopes in raw units and interpolate projected endpoints."""
    x, z, h = [
        project(raw[k], head, name)
        for k, name in (("x", "avgX"), ("z", "avgZ"), ("h", "tail"))
    ]
    left, right = raw["x"].astype(float)
    margin = project(
        np.maximum(left, right) - np.minimum(left, right), detector, "relevant"
    )
    default = x.mean(0)
    scores = np.empty((10, 9, 16, 16))
    scores[2] = default
    opened = np.empty((2, 9, 16, 16), bool)
    changes = (
        project(raw["shifted"][0], head, "avgZ") - z.mean(0),
        project(raw["shifted"][1], head, "tail") - h.mean(0),
    )
    for tick in range(9):
        p = tick / 8
        for arm, ends in enumerate((x, z), 5):
            scores[arm, tick] = ends[1] + p * (ends[0] - ends[1])
        for j, d in enumerate(
            (
                changes[0][tick],
                changes[1][tick],
                (p - 0.5) * (x[0] - x[1]),
                (p - 0.5) * (z[0] - z[1]),
            )
        ):
            allowed = np.where((tick != 4) & (d != 0), d, default)
            arm = (0, 1, 3, 4)[j]
            scores[arm, tick] = np.where(margin > 0, allowed, default)
            if j < 2:
                opened[j, tick] = allowed > 0
            if j == 0:
                scores[7, tick] = allowed
    scores[8] = scores[0, ::-1]
    scores[9] = scores[0]
    return scores, margin, opened


def check_policy(raw, head, detector, policy, i):
    errors = []
    for k, expected in zip(
        ("scores", "margin", "opened"), reconstruct(raw, head, detector), strict=True
    ):
        value = policy[k][i]
        eq(value.shape, expected.shape)
        if k == "opened":
            eq(value.dtype, np.bool_)
            eq(value, expected)
        else:
            np.testing.assert_allclose(
                value, expected, rtol=0, atol=1e-9, equal_nan=False
            )
            eq(value > 0, expected > 0)
            errors.append(np.abs(value - expected).max())
    return errors


def matched(opened, closed, selected, facts, truth, tick):
    """Sum actual and expected answers for two sites per context, paired over twins."""
    lang = (np.arange(16) // 4) % 2
    rates = np.array([selected[:, lang == j].mean() for j in (0, 1)])
    out = np.zeros((2, 2, len(truth), 16))
    for site in range(32):
        ctx = site % 16
        target = facts[ctx].T[(truth[:, :, site] < 0).astype(int)]
        baseline = (closed[ctx] == target).astype(float)
        on = opened[:, :, ctx][:, tick[:, :, site]] == target
        benefit = (on - baseline).mean(axis=2)
        weights = np.stack([selected[ctx], rates[lang]])
        out[:, :, :, ctx] += (benefit @ weights.T).swapaxes(1, 2) + baseline.sum(
            -1
        ).mean(1)
    return out


def check_selection(s, policy, facts, truth):
    tick = s["tick"][0, 0, :, :, 1]
    eq(s["randomContext"].shape, (2, 2, 512, 16))
    for i in (0, 1):
        closed = policy["scores"][i, 2, 4] > 0
        result = matched(
            policy["opened"][i], closed, policy["margin"][i] > 0, facts, truth, tick
        )
        eq(result[:, 0], s["context"][i, 0, 0, :2])
        eq(result[:, 1], s["randomContext"][i])
    diff = s["context"][:, 0, 0, :2] - s["randomContext"]
    eq(s["selectionGain"], diff.sum(-1).mean(-1))
    rng = np.random.default_rng(946101)

    def draw(n):
        return np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        ).astype(float)

    histories, contexts = draw(512), draw(16)
    for i, j in np.ndindex(2, 2):
        values = ((histories @ diff[i, j]) * contexts).sum(-1) / 512
        close(s["selectionCI"][i, j], np.percentile(values, [2.5, 97.5]))


def gates(s):
    wins = (s["gain"][:, 0, 0] >= 8) & (s["ci"][:, 0, 0, :, 0] > 0)
    robust = (s["gain"][:, 0, 1, 1:] >= -1).all(-1)
    eq(s["maintained"], s["restored"] & (s["ci"][:, 0, 0, 1, 0] > -8))
    eq(s["effective"], s["restored"] & wins[:, 2])
    eq(s["superior"], s["restored"] & wins[:, 1:].all(-1) & robust)
    eq(
        s["selective"],
        s["restored"] & (s["selectionGain"] >= 8) & (s["selectionCI"][..., 0] > 0),
    )


def report():
    import rtm_repair_memodayearlygate_data as m

    index = m.read(9518)["index"]
    facts = _labels(index, 951801).reshape(16, 16, 2)
    bank = m.read(9519)
    replay(bank)
    head, detector = pair.read(9486), gate.read(9497)
    policy, s = m.read(9523), m.read(9524)
    eq(policy["scores"].shape, (2, 10, 9, 16, 16))
    eq(policy["opened"].shape, (2, 2, 9, 16, 16))
    eq(policy["margin"].shape, (2, 16, 16))
    valid, errors = [], []
    for i, width in enumerate((1024, 1536)):
        raw = m.read(9521 + i)
        valid.append(capture(raw, width))
        errors.append(check_policy(raw, heads(head, i), heads(detector, i), policy, i))
    decisions(index, bank, bank, policy["scores"], s)
    intervals(s)
    check_selection(s, policy, facts, bank["truth"])
    gates(s)
    valid = np.asarray(valid)
    return {
        "run": 9525,
        "registration": m.REG,
        "sources": [
            m.PINS[k] for k in (9329, 9486, 9497, 9518, 9519, 9521, 9522, 9523, 9524)
        ],
        "layout": "SQL action replay, posterior, hooks, endpoint and relevance scores, all paired decisions, random inclusion weights and intervals. Error columns are maximum absolute score and relevance differences. Claims require intact hooks.",
    }, {
        "reproduced": np.asarray(True),
        "hooks": valid,
        "scoreError": np.asarray(errors),
        "selective": s["selective"] & valid[:, None],
        **{key: s[key] & valid for key in ("maintained", "effective", "superior")},
    }


if __name__ == "__main__":
    import rtm_repair_memodayearlygate_data as m

    m.io.save(m.file(9525, "verify"), *report())
