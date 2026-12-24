"""R9601. Reconstruct the logistic selector, all 26 arms and paired decisions."""

import numpy as np
import rtm_repair_memodayselectgain_data as prior
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayboost_verify import intervals
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaymixgain_certificate import apply, check
from rtm_repair_memodayselectgain_verify import contexts, masks
from rtm_repair_memodaytailpair_audit import project

eq = np.testing.assert_array_equal


def close(actual, expected):
    eq(actual.shape, expected.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, equal_nan=False)


def features(x, head, plain, hint):
    """Keep the historical four-edge ordering after projecting each report."""
    eq(x.shape[:3], (2, 64, 4))
    if x.ndim != 4 or plain.shape not in ((64, 4), (16, 16)):
        raise ValueError("Expected two report states and one plain margin per edge")
    eq(hint.shape, (16, 16))
    if not np.isin(hint, (-1, 0, 1)).all():
        raise ValueError("Invalid clause decision")
    endpoints = project(x.astype(float), head, "avgX")
    eq(endpoints.shape, (2, 16, 16))
    u, v = endpoints
    fields = (plain.reshape(16, 16), np.abs(u - v), -u * v, hint, hint == 0)
    return np.stack(fields, axis=-1).reshape(64, 4, 5)


def training(reader, oof):
    eq(oof.shape, (2, 2, 5, 64, 4))
    data = np.empty((2, 5, 64, 4, 5))
    targets = np.empty((5, 64, 4), bool)
    for k, (source, n, raw) in enumerate(prior.TRAIN):
        panel = source.read(n)
        hint = decisions(panel)
        facts = _labels(panel["index"], 100 * n + 1)
        targets[k] = facts[..., 0] != facts[..., 1]
        for i in range(2):
            data[i, k] = features(
                source.read(raw + i)["x"], heads(reader, i), oof[i, 1, k], hint
            )
    return data, targets


def levels(prob):
    if not ((0 <= prob) & (prob <= 1)).all():
        raise ValueError("Expected probabilities on [0,1]")
    return np.where(prob < 1 / 3, 0, np.where(prob >= 2 / 3, 2, 1))


def paths(old, pred, boost, prob):
    """Retain unchanged controls from the previously certified grid."""
    eq(old.shape, (26, 3, 16, 16))
    eq(pred.shape, (8, 3, 16, 16))
    eq(boost.shape, pred.shape)
    eq(prob.shape, (16, 16))
    level = levels(prob)
    out = old.copy()
    for arm, reader in ((0, 0), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (23, 1)):
        for tick in range(3):
            out[arm, tick] = np.choose(
                level, (pred[reader, 1], pred[reader, tick], boost[reader, tick])
            )
    out[8] = out[0, ::-1]
    out[9] = out[0]
    out[24] = np.where(prob >= 0.5, boost[0], pred[0, 1])
    out[25] = old[0]
    return out


def accuracy(prob, facts):
    eq(prob.shape, (2, 16, 16))
    eq(facts.shape, (16, 16, 2))
    right = (prob >= 0.5) == (facts[..., 0] != facts[..., 1])
    split = right.reshape(2, 2, 2, 4, 16).mean((1, 3, 4))
    return np.column_stack((split.mean(1), split))


def verify_scores(saved, context, groups, acc, hooks):
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    ci, _ = intervals(context)
    eq(saved["restored"], np.asarray(True))
    eq(saved["groupSum"], groups)
    for key, value in (
        ("context", context),
        ("accuracy", acc),
        ("mean", mean),
        ("gain", gain),
        ("ci", ci),
    ):
        close(saved[key], value)
    gates = masks(gain, ci, acc, saved["restored"])
    eq(hooks.shape, (2,))
    eq(hooks.dtype, np.bool_)
    for key, passed in gates.items():
        eq(saved[key], passed)
    return {key: passed & hooks for key, passed in gates.items()}


def report():
    import rtm_repair_memodaymixgain_fit as m

    reader = pair.read(9486)
    params = m.read(9598)
    train, y = training(reader, prior.read(9590)["oof"])
    close(params["gradient"], check(train, y, params))

    panel = prior.read(9586)
    hint = decisions(panel)
    old = prior.read(9593)
    certificate = prior.read(9595)
    eq(certificate["reproduced"], np.asarray(True))
    eq(old["ticks"].shape, (5, 512, 2, 2, 4, 32))
    test = np.empty((2, 64, 4, 5))
    grids = []
    for i in range(2):
        raw = prior.read(9591 + i)
        test[i] = features(raw["x"], heads(reader, i), old["margin"][i, 1], hint)
        grids.append((raw["pred"], raw["boost"]))
        del raw
    prob = apply(test, params)
    policy = m.read(9599)
    eq(policy["prob"].dtype, np.float64)
    close(policy["prob"], prob)
    if policy["level"].dtype.kind not in "iu":
        raise ValueError("Expected integer write levels")
    eq(policy["level"], levels(prob))
    eq(policy["level"], levels(policy["prob"]))
    eq(policy["prob"] >= 0.5, prob >= 0.5)
    expected = np.stack([paths(old["scores"][i], *grids[i], prob[i]) for i in range(2)])
    eq(policy["scores"], expected)

    facts = _labels(panel["index"], 958601).reshape(16, 16, 2)
    context, groups = contexts(expected, old["ticks"], prior.read(9587)["truth"], facts)
    gates = verify_scores(
        m.read(9600), context, groups, accuracy(prob, facts), certificate["hooks"]
    )
    sources = [9486, 9586, 9587, 9590, 9591, 9592, 9593, 9595, 9598, 9599, 9600]
    for _, n, raw in prior.TRAIN:
        sources.extend((n, raw, raw + 1))
    return {
        "run": 9601,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in sorted(sources)],
        "layout": "Independent endpoint projections and logistic gradients on five panels, test probabilities, three write levels, 26 paths, paired intervals and split accuracies. R9595 physical checks mask adoption.",
    }, {"reproduced": np.asarray(True), **gates}


if __name__ == "__main__":
    import rtm_repair_memodaymixgain_fit as m

    m.io.save(m.file(9601, "verify"), *report())
