"""R5019. Certify when no safe member of a read family can beat F."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_paired_guards as paired

game = paired.game
t = game.t
REG = "ab61676c133e123fc9e4bc3ddb9e338246eed861"
LOCK = "aa34765e4a1d26ee453f9fa64ba14105f22710fbee72f6da14d8d91726590581"
LIMIT = F(1, 10**12)


def families():
    names = [(a, m, r) for a in t.ARMS for m in t.METHODS for r in t.MODES]
    side = [(t.ARMS[0], m, t.MODES[0]) for m in paired.finite.SIDE]
    yield "side", side, False
    for arm in t.ARMS:
        yield arm, side + [(arm, "internal", r) for r in t.MODES], False
    yield "direct", side + [q for q in names if q[1] == "direct"], False
    yield "all", names, False
    yield "schedule", names, True


def support(z):
    # One read per branch. Its four corners each choose a separate action.
    best = z.max(axis=-1).clip(min=0).sum(axis=-1)
    choice = best.argmax(axis=-1)
    selected = z[np.arange(len(z))[:, None], np.arange(z.shape[1]), choice]
    active = selected.max(-1) > 0
    action = selected.argmax(-1)
    return best.max(-1).sum(-1), choice, active, action


def search(base, guards, mask):
    n, g = mask.shape
    w = np.zeros((n, g))
    best = w.copy()
    value = support(base)[0]
    initial = value.copy()
    scale = guards.reshape(g, -1)
    avg = 0.0
    sq = 0.0
    # Iterations improve bounds only. A loose search cannot certify a false exclusion.
    for i in range(600):
        z = base + (w @ scale).reshape(base.shape)
        gain, read, use, act = support(z)
        improve = gain < value
        best[improve] = w[improve]
        value = np.minimum(value, gain)
        grad = (
            (
                guards[
                    :,
                    np.arange(base.shape[1])[None, :, None],
                    read[:, :, None],
                    np.arange(4),
                    act,
                ]
                * use
            )
            .sum((-1, -2))
            .T
        )
        assert grad.shape == w.shape
        avg = 0.9 * avg + 0.1 * grad
        sq = 0.99 * sq + 0.01 * grad**2
        w = (
            np.maximum(0, w - (0.1 * (0.1 ** (i // 200))) * avg / (np.sqrt(sq) + 1e-15))
            * mask
        )
    return best, value, initial


def proof(raw, main, rows, weights, readers):
    use = [(main, F(1))] + [(i, F(v)) for i, v in zip(rows, weights, strict=True) if v]
    assert all(x >= 0 for _, x in use)
    actions = raw.shape[-1] // 4
    result = []
    for g in range(raw.shape[3]):
        candidates = []
        for a, m, r in readers:
            values = []
            for j in range(raw.shape[-1]):
                s = sum(
                    x
                    * sum(
                        map(
                            F,
                            raw[
                                i,
                                :,
                                t.MODES.index(r),
                                g,
                                t.ARMS.index(a),
                                t.METHODS.index(m),
                                j,
                            ],
                        )
                    )
                    / 4
                    for i, x in use
                )
                values.append(s)
            candidates.append(
                sum(
                    max(F(0), *values[i : i + actions])
                    for i in range(0, len(values), actions)
                )
            )
        result.append(max(candidates))
    return result


def report():
    p = t.path("5017-paired-guards.json")
    assert t.sha(p) == LOCK
    ref = json.loads(p.read_text())
    keys, b, _, files = game.load(t.ROOT)
    assert ref["source"] == paired.finite.LOCK == t.sha(t.path("5014-sign-bound.json"))
    assert files == json.loads(t.path("5014-sign-bound.json").read_text())["files"]
    results = bounds(ref, keys, b)
    return {"run": 5019, "registration": REG, "source": LOCK, "results": results}


def bounds(ref, keys, b):
    groups, dim = b.shape[2], b.shape[-1]
    assert dim % 4 == 0 and b.shape == (8, 2, groups, 24, 3, 8, dim)
    raw = (
        b.transpose(0, 3, 1, 2, 4, 5, 6)
        .reshape(2, 4, 24, 2, groups, 3, 8, dim)
        .swapaxes(1, 2)
        .reshape(48, 4, 2, groups, 3, 8, dim)
    )
    labels = ref["keys"]
    assert labels == [p + "/" + k for p in game.PANELS for k in keys]
    main = [i for i, k in enumerate(labels) if k.endswith("/all")]
    guards = [i for i, k in enumerate(labels) if not k.endswith("/all")]
    assert len(main) == 8 and len(guards) == 40
    avg = raw.mean(axis=1)
    results = {}
    for name, readers, split in families():
        z = np.stack(
            [
                avg[:, t.MODES.index(r), :, t.ARMS.index(a), t.METHODS.index(m)]
                for a, m, r in readers
            ],
            axis=2,
        ).reshape(48, groups, len(readers), 4, dim // 4)
        assert np.isfinite(z).all()
        allowed = np.array(
            [
                [
                    not split or labels[i].split("/")[2] == labels[j].split("/")[2]
                    for j in guards
                ]
                for i in main
            ]
        )
        # Validate against the original stored coefficients after rounding the multipliers.
        weights, est, start = search(z[main] * 1e6, z[guards] * 1e6, allowed)
        results[name] = {}
        for n, i in enumerate(main):
            assert not weights[n, ~allowed[n]].any()
            u = [F(round(float(x) * 1e9), 10**9) for x in weights[n]]
            q = proof(raw, i, guards, u, readers)
            bound = sum(q)
            f = F(ref["fixed"][i])
            assert abs(float(bound) - est[n] * 1e-6) < 1e-10
            results[name][labels[i]] = {
                "multiplier": {
                    labels[k]: str(x) for k, x in zip(guards, u, strict=True) if x
                },
                "branches": list(map(str, q)),
                "upper": float(bound),
                "fixed": float(f),
                "noConstraints": float(start[n] * 1e-6),
                "status": "excluded" if bound < f - LIMIT else "unresolved",
            }
    return results


def test(actions=2, groups=8):
    # Enumerate all legal corner policies for two readers in one branch.
    rng = np.random.default_rng(501901)
    z = rng.normal(size=(5, groups, 2, 4, actions))
    val, r, use, act = support(z)
    scores = np.concatenate([z, np.zeros((*z.shape[:-1], 1))], -1)
    choices = np.indices((actions + 1,) * 4).reshape(4, -1)
    brute = scores[:, :, :, np.arange(4)[:, None], choices].sum(3).max((2, 3)).sum(1)
    assert abs(val - brute).max() < 1e-12
    selected = z[
        np.arange(5)[:, None, None],
        np.arange(groups)[None, :, None],
        r[:, :, None],
        np.arange(4),
        act,
    ]
    assert abs((selected * use).sum((1, 2)) - val).max() < 1e-12
    return True


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert test()
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
