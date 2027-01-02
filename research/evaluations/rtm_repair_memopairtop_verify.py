"""R8286. Independent rule-mass, question, response and paired-family audit."""

import numpy as np

# Bit s gives the prediction at state s, with the negative rule first.
_BITS = np.array([15, 240, 51, 204, 85, 170, 102, 153], dtype=np.uint8)
_TABLE = np.unpackbits(_BITS[:, None], axis=1, bitorder="little").astype(int)
_TOL = 1e-12


def _check(actual, expected, name):
    actual, expected = map(np.asarray, (actual, expected))
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch")
    if expected.dtype.kind == "f":
        np.testing.assert_allclose(actual, expected, atol=_TOL, rtol=0, err_msg=name)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def _balance(mass):
    diff = np.abs(mass @ _TABLE - 0.5)
    return (diff <= diff.min(-1, keepdims=True) + _TOL).argmax(-1)


def _evidence(sim, truth):
    """Use intact peer profiles and replace only the single damaged vote."""
    if (
        sim.shape != (2, 128, 80)
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1 + _TOL).any()
    ):
        raise ValueError("Expected 80 similarities for every model and wording")
    if truth.shape != (80, 8) or not np.isin(truth, (0, 1)).all():
        raise ValueError("Expected 80 complete binary records")
    exact = (truth[:, None, :] == _TABLE).all(-1)
    if not (exact.sum(-1) == 1).all():
        raise ValueError("Unknown archive rule")
    index = sim.argmax(-1)
    kernel = np.exp(16 * (sim - sim.max(-1, keepdims=True)))
    first, second = np.triu_indices(8, 1)
    damaged = np.packbits(truth.astype(np.uint8), axis=1, bitorder="little")[index, 0]
    damaged = damaged[:, None, :] ^ ((1 << first) | (1 << second))[None, :, None]
    error = np.array([i.bit_count() for i in range(256)], int)[
        damaged[..., None] ^ _BITS
    ]
    ties = error == error.min(-1, keepdims=True)
    conditional = ties / ties.sum(-1, keepdims=True)
    # Every undamaged record is already one of the eight legal rules.
    kernel[np.arange(2)[:, None], np.arange(128), index] = 0
    peer = (kernel @ exact)[:, None]
    total = 1 + kernel.sum(-1)[:, None, :, None]
    return peer / total, conditional / total, conditional, truth[index]


def _legacy(sim, peers, top, conditional, actual, goal, old):
    prior = peers + top
    here, there = _balance(prior), _balance(conditional)
    _check(old["choice"], here, "prior choice")
    _check(old["pastChoice"], there, "historical choice")
    present = _TABLE[goal, here]
    past = np.take_along_axis(actual[:, None], there[..., None], axis=-1)[..., 0]
    gain = np.zeros((*here.shape, 2))
    present_rule = np.empty_like(here)
    past_rule = np.empty_like(here)
    for bit in (0, 1):
        now = np.where(_TABLE.T[here] == bit, prior, -np.inf)
        allowed = _TABLE.T[there] == bit
        chance = (conditional * allowed).sum(-1, keepdims=True)
        joint = peers * chance + top * allowed
        gain[..., 0] += now.max(-1)
        gain[..., 1] += joint.max(-1)
        present_rule[present == bit] = now.argmax(-1)[present == bit]
        past_rule[past == bit] = joint.argmax(-1)[past == bit]
    _check(old["value"], gain, "prior value")
    gap = np.diff(np.sort(sim, axis=-1)[..., -2:], axis=-1)[..., 0]
    audit = (gap[:, None] >= 1 / 16) & ((conditional > 0).sum(-1) > 1)
    better = gain[..., 1] > gain[..., 0] + _TOL
    _check(old["audit"], audit, "gap policy")
    _check(old["pastBetter"], better, "value policy")
    decisions = np.stack(
        (
            present_rule,
            past_rule,
            np.where(audit, past_rule, present_rule),
            np.where(better, past_rule, present_rule),
        ),
        -1,
    )
    return decisions == goal[..., None], present, past


def _questions(mass, previous, h):
    _check(h["mass"], mass, "mass")
    first = mass.argmax(-1)
    rest = mass.copy()
    np.put_along_axis(rest, first[..., None], -np.inf, axis=-1)
    second = rest.argmax(-1)
    choice = (_TABLE[first] != _TABLE[second]).argmax(-1)
    _check(h["choice"], choice, "top-two question")
    best = np.empty((*choice.shape, 2), int)
    noisy = np.empty((*choice.shape, 2, 2), int)
    clean_score = np.zeros_like(choice, dtype=float)
    noisy_score = np.zeros_like(clean_score)
    for bit in (0, 1):
        candidates = np.where(_TABLE.T[choice] == bit, mass, -np.inf)
        best[..., bit] = candidates.argmax(-1)
        clean_score += candidates.max(-1)
        for j, query in enumerate((previous, choice)):
            joint = mass * np.where(_TABLE.T[query] == bit, 0.9, 0.1)
            noisy[..., j, bit] = joint.argmax(-1)
            if j == 1:
                noisy_score += joint.max(-1)
    _check(h["best"], best, "exact reply winners")
    _check(h["noisy"], noisy, "noisy reply winners")
    bound = mass.max(-1) + rest.max(-1)
    _check(clean_score, bound, "exact binary bound")
    # If both noisy replies select the same rule, their joint masses sum to
    # its prior. Otherwise they contribute at most .9 times the top-two sum.
    _check(noisy_score, np.maximum(mass.max(-1), 0.9 * bound), "noisy binary bound")
    return choice, best, noisy


def _summarize(wins, group):
    counts = wins.sum((1, 2), dtype=np.int64)
    diff = wins[..., :1].astype(int) - wins[..., [1, 4]]
    delta = diff.mean((1, 2))
    by_group = np.stack([diff[:, :, group % 8 == i].sum((1, 2)) for i in range(8)])
    draws = np.random.default_rng(828404).integers(8, size=(4096, 8))
    trial = by_group[draws].sum(axis=1) / (128 * 28)
    interval = np.percentile(trial, (2.5, 97.5), axis=0).transpose(1, 2, 0)
    return {
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": ((delta >= 0.01) & (interval[..., 0] > 0)).all(-1),
    }


def check(sim, truth, kind, group, old, previous, h, z):
    """Rebuild the 28 paired trials from similarities, intact records and rule IDs."""
    if (
        kind.shape != (128,)
        or kind.dtype.kind not in "iu"
        or group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.isin(kind, np.arange(8)).all()
        or not np.isin(group, np.arange(16)).all()
    ):
        raise ValueError("Expected 128 held-out rules and paired family IDs")
    _check(np.sort(8 * group + kind), np.arange(128), "crossed family and rule")
    goal = (kind ^ 1)[None, None, :]
    peers, top, conditional, actual = _evidence(sim, truth)
    reference, prior_reply, past_reply = _legacy(
        sim, peers, top, conditional, actual, goal, old
    )
    _check(previous["reply"], prior_reply, "old current reply")
    _check(previous["observed"], past_reply, "historical reply")
    _check(previous["counts"][:, :, 4], reference.sum(axis=(1, 2)), "old sum16 counts")
    _check(previous["byWording"][..., 4], reference.sum(axis=1), "old per-word counts")
    mass = peers + top
    choice, best, noisy = _questions(mass, old["choice"], h)
    bound = np.partition(mass, -2, axis=-1)[..., -2:].sum(-1)
    if (old["value"] > bound[..., None] + _TOL).any():
        raise AssertionError("Old value exceeds binary bound")
    reply = _TABLE[goal, choice]
    chosen = np.take_along_axis(best, reply[..., None], axis=-1)
    wins = np.concatenate((chosen == goal[..., None], reference), axis=-1)
    results = _summarize(wins, group)
    answer = np.stack((prior_reply, reply), axis=-1)
    hits = noisy == goal[..., None, None]
    correct = np.take_along_axis(hits, answer[..., None], axis=-1)
    wrong = np.take_along_axis(hits, 1 - answer[..., None], axis=-1)
    results["noisyRate"] = (9 * correct + wrong).mean(axis=(1, 2, 4)) / 10
    results["reply"] = reply
    results["bound"] = bound
    results["byWording"] = wins[..., 0].sum(axis=1)
    results["byMask"] = wins[..., 0].sum(axis=2)
    for key, expected in results.items():
        _check(z[key], expected, key)
    return results


def report():
    import rtm_repair_memopairtop_policy as p

    io, pins = p.io, p.PINS
    d = io.load(p.p.DEST, pins[8272])
    sim = np.stack(
        [
            io.load(p.p.file(n, name), pins[n])["sim"]
            for n, name in enumerate(p.p.MODELS, 8273)
        ]
    )
    base = io.load(p.p.file(8276, "score"), pins[8276])
    old = io.load(p.prior.DEST, pins[8281])
    previous = io.load(p.prior.file(8282, "score"), pins[8282])
    h = io.load(p.DEST, pins[8284])
    z = io.load(p.file(8285, "score"), pins[8285])
    return {
        "run": 8286,
        "registration": p.REG,
        "sources": [pins[n] for n in (8272, 8273, 8274, 8276, 8281, 8282, 8284, 8285)],
        "layout": "Independent rule reconstruction, exact and noisy binary bounds, previous sum16 decisions and paired bilingual family resampling.",
    }, check(sim, d["archiveTruth"], base["kind"], base["group"], old, previous, h, z)


if __name__ == "__main__":
    import rtm_repair_memopairtop_policy as p

    p.io.save(p.file(8286, "verify"), *report())
