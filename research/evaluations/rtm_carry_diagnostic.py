"""R1646. Choose one diagnostic reply before observing it, with hidden delivery faults."""

import numpy as np
import rtm_carry_reversals as rev
import torch

trial = rev.trial
stream = trial.stream
LOCK = "416fc9280c3426d11fd5650c0a3e3b1fc2f139ad1a27db9681bcfb84cdbb4909"
PATH = rev.PATH.with_name("rtm-autoresearch-1646-diagnostic.npz")
POLICIES = ("fixed", "tool", "repeat", "joint")
REPLY = np.where(stream.trial.REPLY > 0.5, 0.95, 0.05)
FLIP = np.vstack([rev.INTERVALS, np.zeros(8, bool)])
WEIGHTS = np.r_[0.65, np.full(36, 0.15 / 36), 0.10]
WEIGHTS[rev.FULL] += 0.10
OLD = np.r_[0.80, np.full(36, 0.20 / 36), 0.0]
HALF = np.full(16, 0.5)
ONE = np.ones(16)


def options(mass, j, profiles):
    # mass[h,z] is the joint law of the hypothesis and pattern after the primary observation.
    clean = REPLY[np.asarray(profiles) - 1]
    reverse = clean[:, ::-1]
    normal = mass[:-1][~FLIP[:-1, j]].sum(0)
    inverted = mass[:-1][FLIP[:-1, j]].sum(0)
    flipped = reverse * (inverted + 0.5 * mass[-1])
    joint = flipped + clean * (normal + 0.5 * mass[-1])
    p = joint.sum(-1)
    outcomes = (
        np.stack([joint[..., 1::2].sum(-1), flipped.sum(-1)], axis=-1) / p[..., None]
    )
    gains = p.prod(-1)[:, None] * (outcomes[:, 1] - outcomes[:, 0]) ** 2
    return gains, outcomes


def joint(state, obs, base):
    fixed, waiting, active, temp = state
    fault = active[1] * (temp[1] @ obs.sum(1))[:, None]
    return (
        (fixed + waiting) @ obs
        + active[0].sum(-1) @ (temp[0] @ obs)
        + fault.sum(0) @ base
    )


def advance(state, obs, base, mask, move, prior, hazard):
    fixed, waiting, active, temp = state
    normal = obs * mask
    alt = base * mask
    a = normal.sum(1)
    c = obs.sum(1)
    span = active.copy()
    span[0] *= (temp[0] @ a)[:, None]
    span[1] *= (temp[1] @ c)[:, None]
    span[1] *= alt.sum(1)
    fixed = fixed * a + (span * move).sum((0, 1))
    waiting = waiting * a
    span *= 1 - move
    total = fixed.sum() + waiting.sum() + span.sum()
    after = temp * np.stack([a, c])[:, None, :]
    norm = after.sum(-1, keepdims=True)
    np.divide(after, norm, out=after, where=norm > 0)
    active = np.concatenate([span, (hazard[:, None] * waiting)[:, None]], axis=1)
    temp = np.concatenate([after, np.broadcast_to(prior, (2, 1, len(prior)))], axis=1)
    return fixed / total, waiting * (1 - hazard.sum()) / total, active / total, temp


def pick(name, fixed, gains):
    if name == "fixed":
        return fixed
    if name == "repeat":
        return 0
    assert name in ("tool", "joint")
    v = gains[:, 0] + (0.25 if name == "joint" else 0) * gains[:, 1]
    return int(np.argmax(v >= v.max() - 1e-12))


def execute(args, read, fixed_slots, policies=POLICIES, cases=4):
    first, prior, rows, steps, hazard = args
    n = len(rows)
    m = len(policies) * cases
    end = stream.factors.age.hazard(stream.factors.age.baseline(n)[1])
    checks = {t: i for i, t in enumerate(steps)}
    empty = np.zeros((2, 0, len(first)))
    states = [(np.zeros_like(first), first, empty, empty)]
    # Lanes with identical observed prefixes share the exact same state.
    mapping = np.zeros((m, 38), int)
    weights = np.broadcast_to(WEIGHTS, (m, 38)).copy()
    old = OLD.copy()
    original = np.empty(n)
    preds = np.empty((m, n))
    observations = np.empty((m, 8, 4))
    for t, (table, blank, point, _) in enumerate(rows):
        obs, base = table.numpy(), blank.numpy()
        law = np.array([joint(s, obs, base) for s in states])
        mass = law[mapping] * weights[..., None]
        historic = law[mapping[0]] * old[:, None]
        code = np.zeros_like(mapping)
        if t in checks:
            j = checks[t]
            profiles = [point] + [p for p in stream.trial.POINTS if p != point]
            for r in range(m):
                gains, dist = options(mass[r] / mass[r].sum(), j, profiles)
                k = pick(policies[r % len(policies)], fixed_slots[j], gains)
                bit = read(r, j, k)
                assert bit in (0, 1)
                code[r] = 1 + 2 * (profiles[k] - 1) + (FLIP[:, j] ^ bit)
                code[r, -1] = 7
                observations[r, j] = [k, dist[k, bit, 1], *gains[k]]
                mass[r] *= MASKS[code[r]]
            historic *= MASKS[code[0]]
        old = historic.sum(-1) / historic.sum()
        original[t] = historic[:, 1::2].sum() / historic.sum()
        weights = mass.sum(-1)
        weights /= weights.sum(1, keepdims=True)
        preds[:, t] = mass[..., 1::2].sum((1, 2)) / mass.sum((1, 2))
        if t + 1 < n:
            keys, which = np.unique(mapping * 8 + code, return_inverse=True)
            mapping = which.reshape(mapping.shape)
            states = [
                advance(
                    states[key // 8],
                    obs,
                    base,
                    MASKS[key % 8],
                    end[:t][::-1, None],
                    prior,
                    hazard[t],
                )
                for key in keys
            ]
    return preds.reshape(cases, -1, n), observations.reshape(cases, -1, 8, 4), original


MASKS = np.vstack([ONE, REPLY.reshape(-1, 16), HALF])


def simulate(args, bits, slots):
    seen = np.zeros((16, 8), int)

    def read(r, j, k):
        assert seen[r].sum() == j and seen[r, j] == 0
        seen[r, j] += 1
        return int(bits[j, k]) ^ int(rev.FLIPS[r // 4, j])

    p, q, baseline = execute(args, read, slots)
    np.testing.assert_array_equal(seen, 1)
    np.testing.assert_array_equal(q[:, 0, :, 0], np.tile(slots, (4, 1)))
    return p, q, baseline


def audit(args, bits, slots, p, q):
    def changed(r, j, k):
        chosen = int(q[r // 4, r % 4, j, 0])
        return int(bits[j, k]) ^ int(rev.FLIPS[r // 4, j]) ^ int(k != chosen)

    a, b, _ = execute(args, changed, slots)
    np.testing.assert_array_equal(a, p)
    np.testing.assert_array_equal(b, q)
    other = bits.copy()
    other[4:] = 1 - other[4:]
    a, b, _ = simulate(args, other, slots)
    np.testing.assert_array_equal(a[..., : args[3][4]], p[..., : args[3][4]])
    np.testing.assert_array_equal(b[..., :4, :], q[..., :4, :])
    np.testing.assert_array_equal(b[..., 4, 0], q[..., 4, 0])


def prepare():
    assert trial.b.decoder.sha256_file(rev.PATH) == LOCK
    rev.source.load()
    with np.load(rev.PATH, allow_pickle=False) as f:
        original = f["predictions"][0, 4]
    with np.load(trial.PATH, allow_pickle=False) as f:
        slots = f["choices"][0]
    outputs = np.empty((4, 4, 384, 64))
    details = np.empty((4, 4, 384, 8, 4))
    for g, (args, bits) in enumerate(trial.trial.histories()):
        p, q, old = simulate(args, bits, slots[g])
        np.testing.assert_allclose(old, original[g], atol=1e-11, rtol=0)
        if g % 32 == 0:
            audit(args, bits, slots[g], p, q)
        outputs[:, :, g] = p
        details[:, :, g] = q
        if (g + 1) % 8 == 0:
            print("completed", g + 1, flush=True)
    assert g == 383 and 0 <= outputs.min() <= outputs.max() <= 1
    assert 0 <= details[..., 1:].min() <= details[..., 1:].max() <= 1
    return {
        "source": np.array(LOCK),
        "policies": np.array(POLICIES),
        "cases": np.array(rev.CASES),
        "predictions": outputs,
        "details": details,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in result.items():
            np.testing.assert_array_equal(f[k], v)
    print(trial.b.decoder.sha256_file(PATH))
