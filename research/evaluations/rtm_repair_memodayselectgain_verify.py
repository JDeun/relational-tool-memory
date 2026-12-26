"""R9595. Replay trust, selective writes, paired inference and adoption tests."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as writer
from rtm_repair_memodayboost_verify import intervals
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodayclausegate_verify import routing
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayresolve_verify import reconstruct
from rtm_repair_memodayselectgain_audit import check
from rtm_repair_memodayselectgain_certificate import margins
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def replay(bank):
    for k, expected in generate(history.read(9329)["route"], 958701).items():
        eq(bank[k], expected)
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
    dp = [bank[k][..., 4, :] for k in ("prob", "site", "copy", "reply")]
    ticks, groups = reconstruct(bank["old"], *dp)
    for values in (*dp, ticks, groups):
        eq(values[..., :2, :], values[..., 2:, :])
    return ticks


def controls(raw):
    """Both endpoint grids must leave all non-target positions untouched."""
    u = raw["unbound"]
    eq(u.shape, (24, 3))
    valid = not u[:, 0].any() and np.array_equal(u[:, 1], u[:, 2])
    if not np.isfinite(u).all():
        raise ValueError("Invalid unbound diagnostics")
    for key in ("errors", "highError"):
        error = raw[key]
        eq(error.shape, (16, 3, 2))
        if not np.isfinite(error).all() or error.min() < 0:
            raise ValueError("Invalid hook diagnostics")
        valid = valid and error.max() <= 0.001 and not error[..., 1].any()
    return bool(valid)


def physical(raw, contrast, scores):
    """Compare the live selective write to the itemwise reconstruction."""
    measured, margin = raw["physical"], raw["margin"]
    eq(measured.shape, (16, 2, 2, 16))
    eq(margin.shape, (16, 16))
    if not np.isfinite(measured).all() or not np.isfinite(margin).all():
        raise ValueError("Nonfinite selective-write diagnostics")
    actual = measured[:, :, 0].swapaxes(0, 1)
    expected = scores[::2]
    return bool(
        not measured[:, :, 1].any()
        and np.max(np.abs(margin - contrast)) <= 1e-9
        and np.array_equal(margin > 0, contrast > 0)
        and np.max(np.abs(actual.astype(float) - expected)) <= 1e-4
        and np.array_equal(actual > 0, expected > 0)
    )


def choices(margin, hint):
    eq(margin.shape, (2, 16, 16))
    eq(hint.shape, (16, 16))
    if not np.isfinite(margin).all() or not np.isin(hint, (-1, 0, 1)).all():
        raise ValueError("Invalid gate evidence")
    contrast, plain = margin > 0
    return np.stack((contrast, plain, np.where(hint == 0, plain, hint > 0)))


def paths(pred, boost, use):
    """Rebuild the registered arms from each reader's own neutral response."""
    eq(pred.shape, (8, 3, 16, 16))
    eq(boost.shape, pred.shape)
    eq(use.shape, (3, 16, 16))
    eq(use.dtype, np.bool_)
    contrast, plain, lexical = use

    def gated(reader, gate):
        return np.where(gate, boost[reader], pred[reader, 1])

    out = np.empty((26, *pred.shape[1:]), dtype=pred.dtype)
    out[0] = gated(0, contrast)
    out[1:3] = pred[[0, 2]]
    for reader in range(3, 8):
        out[reader] = gated(reader, contrast)
    out[8] = out[0, ::-1]
    out[9] = out[0]
    out[10] = gated(0, plain)
    out[11] = gated(0, lexical)
    out[12] = boost[0]
    out[13:18] = pred[3:]
    out[18:23] = boost[3:]
    out[23] = gated(1, contrast)
    out[24] = np.where(contrast, boost[0], pred[0])
    out[25] = gated(4, plain)
    return out


def contexts(scores, ticks, truth, labels):
    """Index the two fact bits separately before averaging twin histories."""
    n = len(truth)
    eq(truth.shape, (n, 2, 32))
    eq(labels.shape, (16, 16, 2))
    eq(scores.shape, (2, 26, 3, 16, 16))
    eq(ticks.shape, (5, n, 2, 2, 4, 32))
    if (
        not np.isin(truth, (-1, 1)).all()
        or not np.isin(ticks[[0, 2]], (0, 4, 8)).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid history or reader inputs")
    # Scores depend on phase only through the tick, so this also checks restoration.
    eq(ticks[..., :2, :], ticks[..., 2:, :])
    hard, prior = ticks[[0, 2], ..., 1, :].astype(np.intp) // 4
    site = np.arange(32) % 16
    side = (truth[:, None] < 0).astype(np.intp)
    out = np.empty((2, 2, 26, n, 16))
    groups = np.empty((2, 2, 26, 2), dtype=np.int64)
    same = labels[..., 0] == labels[..., 1]
    for model, arm in np.ndindex(2, 26):
        level = prior if arm == 9 else hard
        right = (scores[model, arm, ..., None] > 0) == labels
        values = right.sum(2)[level, site, side]
        stable = (right[..., 0] & same).sum(2)[level, site]
        groups[model, :, arm, 0] = stable.sum((0, 2, 3))
        groups[model, :, arm, 1] = (values - stable).sum((0, 2, 3))
        out[model, :, arm] = (
            (values[..., :16] + values[..., 16:]).mean(2).transpose(1, 0, 2)
        )
    eq(groups.sum(-1), 2 * out.sum((-1, -2)))
    return out, groups


def masks(gain, ci, accuracy, restored):
    eligible = (accuracy[:, 0] >= 0.65) & restored
    wins = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    return {
        "improved": eligible & wins[:, [1, 2, 12]].all(1),
        "superior": eligible & wins[:, 1:].all(1),
    }


def report():
    import rtm_repair_memodayselectgain_data as m

    panel, bank, detector, policy, s = map(m.read, (9586, 9587, 9590, 9593, 9594))
    facts = _labels(panel["index"], 958601).reshape(16, 16, 2)
    ticks = replay(bank)
    eq(policy["ticks"].shape, (5, 512, 2, 2, 4, 32))
    eq(policy["ticks"], ticks)
    reader = pair.read(9486)
    hint = decisions(panel)
    eq(policy["margin"].dtype, np.float64)
    eq(policy["use"].dtype, np.bool_)
    eq(policy["margin"].shape, (2, 2, 16, 16))
    eq(policy["use"].shape, (2, 3, 16, 16))
    eq(policy["scores"].shape, (2, 26, 3, 16, 16))
    errors, valid = [], []
    for i, width in enumerate((1024, 1536)):
        raw = m.read(9591 + i)
        eq(raw["x"].shape[-1], width)
        errors.append(check(raw, writer.read(9553 + i), heads(reader, i)))
        ref = margins(raw["x"], raw["neutral"], heads(detector, i))
        np.testing.assert_allclose(
            policy["margin"][i], ref, rtol=0, atol=1e-9, equal_nan=False
        )
        use = choices(ref, hint)
        eq(policy["use"][i], use)
        eq(policy["margin"][i] > 0, use[:2])
        scores = paths(raw["pred"], raw["boost"], use)
        eq(policy["scores"][i], scores)
        live = physical(raw, ref[0], scores[0])
        valid.append(controls(raw) and live)
    hooks = np.asarray(valid)
    # Also parse the two clauses independently and test both sentence orders.
    routing(panel, policy["margin"][:, 1], 958601, hint, policy["use"][:, 2])
    conflict = facts[..., 0] != facts[..., 1]
    accuracy = (policy["use"] == conflict).mean((-1, -2))
    context, groups = contexts(policy["scores"], ticks, bank["truth"], facts)
    eq(s["groupSum"], groups)
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    ci, _ = intervals(context)
    eq(s["restored"], np.asarray(True))
    eq(s["accuracy"], accuracy)
    eq(s["context"], context)
    eq(s["mean"], mean)
    eq(s["gain"], gain)
    np.testing.assert_allclose(s["ci"], ci, rtol=0, atol=1e-10, equal_nan=False)
    gates = masks(gain, ci, accuracy, s["restored"])
    for key, values in gates.items():
        eq(s[key], values)
    return {
        "run": 9595,
        "registration": m.REG,
        "sources": [
            m.PINS[k] for k in (9329, 9486, 9553, 9554, 9586, 9587, *range(9590, 9595))
        ],
        "layout": "Independent DP replay, two reader grids, detector margins, lexical gate, 26 response paths and paired decision checks. Hook diagnostics mask verified gates. Projection errors by model, strength and reader.",
    }, {
        "reproduced": np.asarray(True),
        "hooks": hooks,
        "scoreError": np.stack(errors),
        **{k: hooks & v for k, v in gates.items()},
    }


if __name__ == "__main__":
    import rtm_repair_memodayselectgain_data as m

    m.io.save(m.file(9595, "verify"), *report())
