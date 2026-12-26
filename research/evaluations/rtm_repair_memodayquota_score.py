"""R8868. Replay precommitted routes on the same sequential request traces."""

import numpy as np
import rtm_repair_memodaylifetime_data as live
import rtm_repair_memodayquota_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 886701
PATHS = (0, 2, 3, 4)
RISK = 4
RIVALS = (7, 0, 5, 6)


def _paired(correct):
    """Keep uniform inclusion probabilities fixed, even in resampled families."""
    grouped = correct.reshape(2, 10, 32, 8).sum(-1)
    diff = grouped[:, RISK, None] - grouped[:, RIVALS]
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    simulated = diff[:, :, draws].sum(-1) / 256
    bounds = np.quantile(simulated, (0.025, 0.975), axis=-1)
    return diff.sum(-1) / 256, np.moveaxis(bounds, 0, -1)


def _expect(weights, values):
    """Mix outcomes, never the binary answers before scoring them."""
    return np.einsum("rpa,mapj->mrpj", weights, values)


def summarize(routes, ep, raw, lock, truth):
    uncertain = _codes(routes["uncertain"], (64,), 2)
    weights = routes["weights"]
    if (
        weights.shape != (10, 64, 4)
        or weights.dtype != np.float64
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not (weights.sum(-1) == 1).all()
    ):
        raise ValueError("Each policy requires a probability vector over four paths")
    choice = _codes(ep["choice"], (64,), 2)
    sequence = _codes(ep["sequence"], (64, 4), 4)
    if not (np.sort(sequence, axis=1) == np.arange(4)).all():
        raise ValueError("Each policy must cover four distinct requests")
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    ordered = reports[p[:, None], sequence]
    same = ordered[..., 0] == ordered[..., 1]
    actual = np.take_along_axis(target, sequence, axis=1)
    selected = np.take_along_axis(reports[p, :, choice], sequence, axis=1)
    pred = _codes(lock["pred"], (2, 6, 64, 4), 2)[:, PATHS]
    correct = _expect(weights, pred == actual)
    follows = _expect(weights, pred == selected)

    def total(key):
        values = np.stack([row[key] for row in raw])
        if (
            values.shape != (2, 6, 64, 4)
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
            or (values <= 0).any()
        ):
            raise ValueError(f"Invalid request measurement {key}")
        return _expect(weights, values[:, PATHS]).sum((2, 3))

    groups = np.stack((uncertain == 0, uncertain == 1))
    group_n = groups.sum(1)
    source_hits = (groups & (choice == source)).sum(1)
    agreement = np.stack((same, ~same))

    def split(values):
        return np.einsum("mrpj,gp,apj->mrga", values, groups, agreement)

    by_group = split(correct)
    fidelity_group = split(follows)
    wall = total("wallMs")
    hits = correct.sum((2, 3))
    goodput = 1000 * hits / wall
    delta, ci = _paired(correct)
    uniform, *others = RIVALS
    passed = (
        (hits[:, RISK] >= hits[:, uniform] + 3)
        & (hits[:, uniform] > 0)
        & (
            100 * hits[:, RISK] * wall[:, uniform]
            >= 101 * hits[:, uniform] * wall[:, RISK]
        )
        & (ci[:, 0, 0] > 0)
    )
    unique = (
        (hits[:, RISK, None] > hits[:, others])
        & (
            hits[:, RISK, None] * wall[:, others]
            > hits[:, others] * wall[:, RISK, None]
        )
        & (ci[:, 1:, 0] > 0)
    ).all(1)
    return {
        "groupN": group_n,
        "correctSources": source_hits,
        "sourceRate": np.divide(
            source_hits, group_n, out=np.full(2, -1.0), where=group_n > 0
        ),
        "quota": weights.sum(1),
        "hits": hits,
        "fidelity": follows.sum((2, 3)),
        "wallMs": wall,
        "tokens": total("tokens"),
        "goodput": goodput,
        "byGroup": by_group.sum(-1),
        "byAgreement": by_group.sum(-2),
        "byGroupAgreement": by_group,
        "fidelityByGroup": fidelity_group.sum(-1),
        "fidelityByAgreement": fidelity_group.sum(-2),
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
    }


def report():
    ep, qwen, gemma, lock = map(live.read, range(8861, 8865))
    result = summarize(data.read(8867), ep, (qwen, gemma), lock, live.labels())
    return {
        "run": 8868,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8861, 8862, 8863, 8864, 8867)],
        "arms": data.ARMS,
        "seed": SEED,
        "layout": (
            "Expected counts by model and route. Groups stable then uncertain, "
            "reports same then different. Source rate -1 for an empty group. "
            "Quota counts policies per direct, internal, explicit and off path. "
            "Correct/s divides expected true hits by expected seconds. Replayed "
            "times omit routing overhead. Paired rate differences compare riskCopy "
            "with uniformCopy, direct, riskExplicit and riskOff. Separate tests "
            "for allocation and unique benefit. This reuses the R8860 panel."
        ),
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8868, "score"), *report())
