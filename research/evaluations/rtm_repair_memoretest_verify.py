"""R7703. Check 49 generator conditions using a common six-state filter."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocaution_verify import predict, recount
from rtm_repair_memodrift_verify import _binary


def _validate(z):
    start = _binary(z["start"], (49, 512, 2))
    truth = _binary(z["truth"], (49, 512, 64, 2))
    seen = _binary(z["seen"], (49, 512, 64))
    saved = _binary(z["pick"], (49, 512, 64, 5, 2))
    previous = start
    for t in range(64):
        current = truth[:, :, t]
        np.testing.assert_array_equal(current[..., t % 2], seen[:, :, t])
        changed = (current != previous).sum(-1).reshape(7, 7, 512)
        joint = [0]
        exclusive = [2]
        if t < 32:
            joint.append(3)
        if 24 <= t < 48:
            exclusive.append(4)
        else:
            joint.append(4)
        if (t // 8) % 2 == 0:
            joint.append(5)
        if (changed[:, joint] == 1).any() or (changed[:, exclusive] == 2).any():
            raise ValueError("Impossible scheduled transition")
        previous = current
    return start, truth, seen, saved


def path_effects(start, seen, truth, pick):
    # The hidden tool was public one step ago, except for the initial
    # right-hand tool whose state was given at the outset.
    last = np.concatenate((start[:, :, 1:2], seen[:, :, :-1]), axis=2)
    counts = np.zeros((*seen.shape[:2], 5), np.int64)
    for public in (0, 1):
        steps = slice(public, None, 2)
        hidden = 1 - public
        old = last[:, :, steps, None]
        chosen = pick[:, :, steps, :, hidden]
        np.testing.assert_array_equal(chosen[..., 2], old[..., 0])
        np.testing.assert_array_equal(
            pick[:, :, steps, :, public],
            np.broadcast_to(seen[:, :, steps, None], chosen.shape),
        )
        # A switch gains one correct step if the last observed value
        # was stale, otherwise it loses one. No switch changes nothing.
        payoff = np.where(truth[:, :, steps, None, hidden] == old, -1, 1)
        counts += ((chosen != old) * payoff).sum(axis=2)
    return counts / seen.shape[2]


def verify(x, z, y):
    start, truth, seen, saved = _validate(z)
    # Block on generator setting to keep intermediate arrays small.
    frames = []
    effects = []
    for i in range(0, 49, 7):
        rows = slice(i, i + 7)
        pick = predict(start[rows], seen[rows])
        np.testing.assert_array_equal(saved[rows], pick)
        frames.append(recount(x, truth[rows], pick))
        effects.append(path_effects(start[rows], seen[rows], truth[rows], pick))
    result = {
        k: np.concatenate([a[k] for a in frames]) for k in ("restore", "response")
    }
    gain = np.concatenate(effects)
    mean = gain.mean(axis=1)
    score = result["restore"].mean(axis=1)
    np.testing.assert_array_equal(mean, score - score[:, 2:3])
    result["pathGain"] = gain[:, :, 3]
    result["floor"] = np.stack([mean[:21].min(0), mean[21:].min(0)])
    _check({k: y[k] for k in result}, result)
    # The path-level contrasts cross-check each difference of marginal
    # restoration rates and keep the paired samples available for audit.
    a, b = (3, 3, 1), (2, 1, 2)
    delta = gain[..., a] - gain[..., b]
    result["pathContrast"] = delta
    result["meanContrast"] = delta.mean(1)
    np.testing.assert_array_equal(result["meanContrast"], score[:, a] - score[:, b])
    result["worstAll"] = mean.min(0)
    return result


def report(*, save=False):
    import rtm_repair_memofactor_data as src
    import rtm_repair_memoretest_policy as p

    sources = (7689, 7701, 7702)
    paths = (src.file(7689, "policy"), p.file(7701, "policy"), p.file(7702, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7703,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Replay all public disclosures. Tally signed gains over hold per path. Contrasts are 3 minus 2, 3 minus 1 and 1 minus 2. Floors are worst condition means over hold.",
    }
    if save:
        p.io.save(p.file(7703, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
