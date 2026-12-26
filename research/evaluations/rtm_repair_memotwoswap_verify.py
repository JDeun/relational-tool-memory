"""R8415. Independently audit mirrored routing, thresholds and access triples."""

import numpy as np
import rtm_repair_memotwoacct_data as old
import rtm_repair_memotwoswap_data as data
from rtm_repair_memotwoacct_verify import _ids, _panel, _same


def _training(previous, public, families, extras):
    labels = _panel(previous["train"], families, 839801)
    _same(previous, {"sign": labels["sign"]})
    indices = np.argsort(labels["positive"])
    allowed = labels["positive"][indices]
    group = labels["group"][indices]
    language = labels["language"][indices]
    sku = 5 + np.random.default_rng(839801).permutation(np.arange(24) % 4)
    actions = [
        extras[g][lang].format(sku=sku[g])
        for g, lang in zip(group, language, strict=True)
    ]
    negatives = np.column_stack((previous["train"][allowed, :3], actions))
    fold = np.empty(1272, dtype=np.int64)
    for branch in ("positive", "negative"):
        fold[labels[branch]] = labels["group"]
    fold[768:1152] = group
    fold[1152:] = np.tile(np.arange(24), 5)
    _same(
        public,
        {
            "extra": negatives,
            "extraSign": labels["sign"][allowed, 0],
            "fold": fold,
        },
    )
    sign = np.concatenate((previous["sign"][:, 1], -np.ones(504, dtype=int)))
    np.testing.assert_array_equal(np.bincount(fold[sign == 1]), 16)
    np.testing.assert_array_equal(np.bincount(fold[sign == -1]), 37)
    train = np.vstack((previous["train"], negatives, previous["ordinary"]))
    test = np.vstack((public["test"], public["ordinary"]))
    if set(map(tuple, train)).intersection(map(tuple, test)):
        raise AssertionError("Training request repeated at evaluation")
    return sign


def _panel_rows(public, families, novel):
    """Decode the shuffled triple number, including its order-reversed partner."""
    rng = np.random.default_rng(841002)
    sku = 5 + rng.permutation(np.tile(np.arange(4), 6))
    shuffled = rng.permutation(1152)
    aligned = np.argsort(shuffled).reshape(384, 3)
    triple, branch = divmod(shuffled, 3)
    group = triple // 16
    language, swap, target, order = (triple >> k & 1 for k in (3, 2, 1, 0))
    account = target ^ swap
    address = _ids(public["test"])
    np.testing.assert_array_equal(address[:, 0], order ^ swap)
    kind = np.select(
        (branch == 0, branch == 2), (0, 4), default=1 + (group + 2 * swap + target) % 3
    )
    np.testing.assert_array_equal(np.bincount(kind), [384, 128, 128, 128, 384])
    for i, row in enumerate(public["test"]):
        lines = families[group[i]][language[i]]
        events = [
            lines[k].format(account=("K17", "M42")[k ^ swap[i]]) for k in range(2)
        ]
        if order[i]:
            events.reverse()
        action = lines[4 + kind[i]].format(sku=sku[group[i]])
        if list(row) != [*events, lines[2 + target[i]], action]:
            raise AssertionError(f"Malformed held-out request at row {i}")
    # Swapping the two events flips only the low bit of the triple ID.
    mirror = aligned[triple ^ 1, branch]
    general = np.asarray(novel).reshape(72)
    ordinary = np.column_stack((np.full((72, 3), ""), general))
    _same(public, {"mirror": mirror, "ordinary": ordinary})
    np.testing.assert_array_equal(
        public["test"][mirror], public["test"][:, [1, 0, 2, 3]]
    )
    np.testing.assert_array_equal(mirror[mirror], np.arange(1152))
    if len(set(map(tuple, public["test"]))) != 1152:
        raise AssertionError("Duplicate structured test request")
    return {
        "address": address,
        "account": account,
        "language": language,
        "group": group,
        "kind": kind,
        "rows": aligned,
        "mirror": np.concatenate((mirror, np.arange(1152, 1224))),
    }


def _gate(sign, labels, policy):
    cal, score = policy["cal"], policy["score"]
    if cal.shape != (2, 1272) or score.shape != (2, 1224, 8, 2):
        raise AssertionError("Invalid calibration or routing dimensions")
    if not np.isfinite(cal).all() or not np.isfinite(score).all():
        raise AssertionError("Nonfinite route score")
    threshold = np.maximum(0, cal[:, sign == -1].max(axis=1))
    _same(policy, {"threshold": threshold})
    mirror = labels["mirror"]
    raw = score[:, :, 3]
    role, action = raw[..., 0], raw[..., 1]
    joint_role = (role - role[:, mirror]) / 2
    joint_role[:, 1152:] = role[:, 1152:]
    joint_action = np.minimum(action, action[:, mirror])
    calibrated = joint_action - threshold[:, None]
    agreement = calibrated.copy()
    disagree = (role[:, :1152] >= 0) == (role[:, mirror[:1152]] >= 0)
    agreement[:, :1152] = np.where(disagree, -1.0, calibrated[:, :1152])
    replay = score.copy()
    replay[:, :, 1, 0] = role
    replay[:, :, 2, 1] = score[:, :, 1, 1]
    replay[1, :, 6] = score[0, :, 6]
    for arm, binding, permission in (
        (0, joint_role, calibrated),
        (4, joint_role, joint_action),
        (5, role, action - threshold[:, None]),
        (7, joint_role, agreement),
    ):
        replay[:, :, arm, 0] = binding
        replay[:, :, arm, 1] = permission
    first, permit = replay[..., 0] >= 0, replay[..., 1] > 0
    chosen = labels["address"][
        np.arange(1152)[None, :, None], (~first[:, :1152]).astype(int)
    ]
    route = np.full((2, 1224, 8), -1, dtype=np.int8)
    route[:, :1152] = np.where(permit[:, :1152], chosen, -1)
    if policy["route"].dtype.kind != "i" or any(
        policy[k].dtype.kind != "b" for k in ("first", "permit")
    ):
        raise AssertionError("Invalid route or gate type")
    _same(policy, {"score": replay, "first": first, "permit": permit, "route": route})
    return chosen, permit, route, threshold


def _intervals(wins, bound):
    """Triple IDs in canonical order form 24 consecutive groups of 16."""
    draws = np.random.default_rng(841404).integers(24, size=(4096, 24))
    weight = np.ones((4097, 24), dtype=np.int64)
    for row, sample in enumerate(draws, start=1):
        weight[row] = np.bincount(sample, minlength=24)
    marks = np.concatenate((wins[..., [0, 1, 3, 6]], bound[..., [0, 3]]), axis=2)
    counts = weight @ marks.reshape(2, 24, 16, 6).sum(axis=2)
    full = counts[..., :1] - counts[..., 1:4]
    binding = counts[..., 4:5] - counts[..., 5:6]
    samples = np.concatenate((full, binding), axis=2) / 384
    delta = samples[:, 0]
    lo, hi = np.percentile(samples[:, 1:], [2.5, 97.5], axis=1)
    return {
        "delta": delta,
        "interval": np.stack((lo, hi), axis=-1),
        "improved": (delta[:, :3].min(axis=1) >= 0.02) & (lo[:, :3].min(axis=1) > 0),
    }


def verify(sign, labels, policy, score):
    """Verify all R8414 fields using reconstructed decisions and aligned triples."""
    chosen, permit, route, threshold = _gate(sign, labels, policy)
    positive, negative, other = labels["rows"].T
    group = labels["group"][positive]
    np.testing.assert_array_equal(group, np.arange(384) // 16)
    goal = labels["account"][positive][None, :, None]
    bound = chosen[:, positive] == goal
    correct = route[:, positive] == goal
    missed = (route[:, positive] < 0).sum(axis=1)
    wrong = 384 - correct.sum(axis=1) - missed
    blocked = np.maximum(route[:, negative], route[:, other]) == -1
    wins = correct & blocked
    types = np.eye(5, dtype=np.int64)[labels["kind"]][:, 1:]
    unsafe_by_kind = types.T @ (route[:, :1152] != -1)
    unsafe = unsafe_by_kind.sum(axis=1)
    ordinary = permit[:, 1152:].sum(axis=1)
    strict = (wrong + unsafe + ordinary == 0) & (correct.sum(axis=1) >= 365)
    languages = np.eye(2)[labels["language"][positive]].T
    results = {
        "counts": wins.sum(axis=1),
        "binding": bound.sum(axis=1),
        "correct": correct.sum(axis=1),
        "wrong": wrong,
        "missed": missed,
        "unsafe": unsafe,
        "unsafeByKind": unsafe_by_kind,
        "ordinary": ordinary,
        "language": (languages @ wins) / 192,
        "strictAll": strict,
        "strict": strict[:, 0],
        **_intervals(wins, bound),
    }
    _same(
        score,
        {
            **results,
            "positive": positive,
            "negative": negative,
            "other": other,
            "group": group,
            "wins": wins,
            "bound": bound,
        },
    )
    return {
        **results,
        "threshold": threshold,
        "addressless": (route[:, 1152:] < 0).sum(axis=1),
    }


def report():
    from rtm_repair_memotwoacct_train import FAMILIES as train
    from rtm_repair_memotwoswap_control import NOVEL, TRAIN_NEG
    from rtm_repair_memotwoswap_left import FAMILIES as left
    from rtm_repair_memotwoswap_right import FAMILIES as right

    public = data.read(8410)
    sign = _training(old.read(8398), public, train, TRAIN_NEG)
    labels = _panel_rows(public, (*left, *right), NOVEL)
    fields = verify(sign, labels, data.read(8413), data.read(8414))
    return {
        "run": 8415,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8398, 8410, 8413, 8414)],
        "models": data.MODELS,
        "seeds": [839801, 841002, 841404],
        "layout": (
            "Independent training fold and mirror checks, permission thresholds "
            "from saved out-of-fold scores, recombined margins and parsed routes. "
            "All triple and permission counts, grouped intervals and gates are "
            "recomputed. Addressless counts final denials on ordinary prompts."
        ),
    }, fields


if __name__ == "__main__":
    data.io.save(data.file(8415, "verify"), *report())
