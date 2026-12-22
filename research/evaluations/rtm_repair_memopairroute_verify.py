"""R8280. Replay single-record checks and bilingual paired comparisons."""

import numpy as np
from rtm_repair_memoauditwhich_replay import _transfers
from rtm_repair_memoauditwhich_replay import replay as history
from rtm_repair_memodispute_replay import _normalize
from rtm_repair_memodispute_replay import replay as evidence

_TOL = 1e-12


def _lead(count):
    differences = count[..., 0, 0, None, None] - count
    best = differences[..., 2:].min(axis=(-2, -1))
    return np.stack((differences[..., 1, 0], differences[..., 2, 0], best), axis=-1)


def check(actions, target, keep, group, kind, z):
    """Check outcomes by counting fully correct requests within paired families."""
    if actions.shape != (2, 2, 128, 8, 3, 26) or actions.dtype.kind != "b":
        raise ValueError("Invalid policy or reader axes")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary target integers")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(-1) == 7).all()
    ):
        raise ValueError("Each request needs seven held-out states")
    for values, size in ((group, 16), (kind, 8)):
        if (
            values.shape != (128,)
            or values.dtype.kind not in "iu"
            or not np.isin(values, np.arange(size)).all()
        ):
            raise ValueError("Invalid family or rule IDs")
    for family in range(16):
        if not np.array_equal(np.sort(kind[group == family]), np.arange(8)):
            raise ValueError("Incomplete family-rule crossing")

    counts = np.empty((2, 2, 3, 26), np.int64)
    by_language = np.empty((2, 2, 2, 3), np.int64)
    by_kind = np.empty((2, 2, 8, 3), np.int64)
    rate = np.empty((3, 2, 3, 26))
    delta = np.empty((3, 2, 3))
    interval = np.empty((3, 2, 3, 2))
    draws = np.random.default_rng(827804).integers(8, size=(4096, 8))
    for m in (0, 1):
        paired = np.zeros((2, 8, 3, 26), np.int64)
        for version in (0, 1):
            rows = actions[version, m][keep[m]]
            matches = rows == target[keep[m], None, None]
            wins = matches.reshape(128, 7, 3, 26).all(axis=1)
            counts[version, m] = wins.sum(axis=0)
            for lang in (0, 1):
                by_language[version, m, lang] = wins[group // 8 == lang, :, 0].sum(
                    axis=0
                )
            for k in range(8):
                by_kind[version, m, k] = wins[kind == k, :, 0].sum(axis=0)
                paired[version, k] = wins[group % 8 == k].sum(axis=0)
        for env, stale in enumerate((1, 5, 9)):
            weights = np.array([10 - stale, stale])
            totals = np.tensordot(weights, counts[:, m], axes=1)
            rate[env, m] = totals / 1280
            delta[env, m] = _lead(totals) / 1280
            families = np.tensordot(weights, paired, axes=1)
            # Each family contains sixteen requests, so its mixed count is
            # at most 160. Sum in int64 before selecting the direct winner.
            replicated = families.astype(np.uint8)[draws].sum(axis=1, dtype=np.int64)
            interval[env, m] = (
                np.percentile(_lead(replicated), (2.5, 97.5), axis=0).T / 1280
            )

    passed = (delta >= (0.01, 0.01, 0.02)) & (interval[..., 0] > 0)
    language_gain = by_language[..., 0] - by_language[..., 1]
    result = {
        "counts": counts,
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": passed[..., :2].all(axis=2),
        "internal": passed.all(axis=2),
        "byLanguage": by_language,
        "byKind": by_kind,
        "bothLanguages": (language_gain.sum(axis=0) > 0).all(axis=1),
    }
    for key, expected in result.items():
        observed = np.asarray(z[key])
        if observed.shape != expected.shape or observed.dtype != expected.dtype:
            raise AssertionError(f"Invalid shape or dtype for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                observed, expected, atol=1e-12, rtol=0, err_msg=key
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=key)
    return result


def _current(emb, bits, train, index, choice, displayed):
    """Rebuild 24 direct actions for either reply under either history."""
    old, new, left, right, qty = bits[:128].astype(int).transpose(2, 0, 1)
    state = 4 * qty + 2 * (old ^ new) + (left ^ right)
    profiles = 2.0 * np.take_along_axis(train, state.argsort(axis=1), axis=1) - 1
    raw = _normalize(emb.astype(float))
    center = raw - raw[:128].mean(axis=0)
    center[np.linalg.norm(center, axis=1) <= _TOL] = 0
    unit = _normalize(center)
    cosine = unit[128:] @ unit[:128].T
    transfer = np.stack((*_transfers(unit, True), *_transfers(raw, False)))
    q, m, p = 2 * ((np.arange(8) >> np.array([[2], [1], [0]])) & 1) - 1
    rules = np.stack([sign * axis for axis in (q, m, p, m * p) for sign in (1, -1)])
    visible = np.broadcast_to(profiles, (128, 128, 8)).copy()
    current = np.empty((2, 128, 2, 8, 24), dtype=bool)
    for version in (0, 1):
        if version:
            visible[np.arange(128), index] *= -1
        margins = np.einsum("kij,ijt->ikt", transfer, visible)
        margins[np.abs(margins) <= _TOL] = 0
        for i, probe in enumerate(choice):
            for reply in (0, 1):
                out = current[version, i, reply]
                sign = 2 * reply - 1
                candidates = np.flatnonzero(visible[i, :, probe] == sign)
                similarity = cosine[i, candidates]
                diff = similarity - similarity.max()
                eligible = visible[i, candidates][:, displayed[i]]
                out[:, 0] = (
                    np.average(eligible, axis=0, weights=np.exp(16 * diff)) > _TOL
                )
                out[:, 1] = eligible[np.flatnonzero(diff >= -_TOL)[0]] > 0
                compatible = rules[rules[:, probe] == sign]
                scores = margins[i] @ compatible.T / 8
                scores -= scores.max(axis=1, keepdims=True)
                predictions = compatible[:, displayed[i]]
                out[:, 2::2] = predictions[(scores >= -_TOL).argmax(axis=1)].T > 0
                weight = np.exp(8 * scores)
                out[:, 3::2] = (
                    weight @ predictions / weight.sum(axis=1, keepdims=True)
                ).T > _TOL
    return current


def _verify_model(d, x, h, base, z, m):
    """Audit precommitted branches, then combine only the selected observations."""
    eq = np.testing.assert_array_equal
    args = x["emb"], d["bits"], d["train"]
    prior = evidence(*args)
    choice, states = prior["choice"], prior["states"]
    hist = history(*args, choice)
    eq(choice, x["choice"][128:])
    eq(choice, h["choice"][m])
    eq(hist["index"], x["staleIndex"])
    eq(hist["index"], h["index"][m])
    np.testing.assert_allclose(hist["gap"], h["gap"][m], atol=1e-11, rtol=0)
    use_past = hist["gap"] >= 1
    eq(use_past, h["audit"][m])
    eq(use_past.sum(), z["audited"][m])
    eq(hist["stored"], h["stored"][:, m])
    eq(hist["stored"][0], z["observed"][m])
    keep = states != choice[:, None]
    reply = base["target"][~keep]
    eq(keep, base["repKeep"][m])
    eq(reply, base["repReply"][m])

    # Raw captures use the old bank only in the last four arms. Off is
    # shared. Partial-damage predictions cannot contribute to this replay.
    logits = x["logits"]
    if logits.shape != (1024, 2, 15, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid paired logits")
    for arm in (8, 13, 14):
        eq(logits[:, 0, arm], logits[:, 1, arm])
    decisions = logits.argmax(axis=-1).reshape(128, 8, 2, 15)
    direct = _current(*args, hist["index"], choice, states)
    past, current = h["past"][:, m], h["current"][:, m]
    eq(past[..., 2:], hist["past"])
    eq(current[..., 2:], direct)
    selected = np.empty((2, 128, 8, 3, 26), dtype=bool)
    for version in (0, 1):
        eq(past[version, ..., 0], decisions[:, :, 0, 13 + version])
        eq(past[version, ..., 1], decisions[:, :, 0, 8])
        eq(current[version, ..., 0], decisions[:, :, :, 11 + version].swapaxes(1, 2))
        eq(current[version, ..., 1], decisions[:, :, :, 8].swapaxes(1, 2))
        for i, answer in enumerate(reply):
            now = current[version, i, int(answer)]
            # A historical check detects a complete inversion, returning
            # the intact no-current-report branch regardless of history.
            earlier = past[0, i]
            selected[version, i, :, 0] = earlier if use_past[i] else now
            selected[version, i, :, 1] = now
            selected[version, i, :, 2] = earlier
    return selected


def report():
    import rtm_repair_memopairroute_policy as p

    io, pins = p.p.io, p.p.PINS
    d = io.load(p.p.DEST, pins[8272])
    base = io.load(p.p.file(8276, "score"), pins[8276])
    h = io.load(p.DEST, pins[8278])
    z = io.load(p.file(8279, "score"), pins[8279])
    rebuilt = []
    for m, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8273 + m, name), pins[8273 + m])
        rebuilt.append(_verify_model(d, x, h, base, z, m))
    actions = np.stack(rebuilt, axis=1)
    return {
        "run": 8280,
        "registration": p.REG,
        "sources": [pins[n] for n in (8272, 8273, 8274, 8276, 8278, 8279)],
        "layout": "Single-record selection, no-current and both current branches, paired language-family intervals and language and rule totals.",
    }, check(actions, base["target"], base["repKeep"], base["group"], base["kind"], z)


if __name__ == "__main__":
    import rtm_repair_memopairroute_policy as p

    p.p.io.save(p.file(8280, "verify"), *report())
