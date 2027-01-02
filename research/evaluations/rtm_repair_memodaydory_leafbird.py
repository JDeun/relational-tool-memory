"""LEAFBIRD. Exact sign screens and a stronger dependent-projection baseline."""

import json

import rtm_repair_memodaydory_gerygone as t
import torch

D = t.D


def interval(x, dot, c):
    # Cauchy-Schwarz on the component orthogonal to the axis already read.
    radius = (
        (1 - c.square()).clamp_min(0) * (x.square().sum(1) - dot.square()).clamp_min(0)
    ).sqrt()
    center = (dot * c).abs()
    return torch.cosh(1.25 * (center - radius).clamp_min(0)), torch.cosh(
        1.25 * (center + radius)
    )


def certify(s, t0, left, right):
    lo = torch.minimum(s * left[0], s * left[1]) + torch.minimum(
        t0 * right[0], t0 * right[1]
    )
    hi = torch.maximum(s * left[0], s * left[1]) + torch.maximum(
        t0 * right[0], t0 * right[1]
    )
    # Stay conservative near numerical ties.
    pad = 1e-11 * (1 + (s * left[1]).abs() + (t0 * right[1]).abs())
    return (lo > pad) | (hi < -pad), lo > pad


def direct(dots, prior):
    rho = t.update(dots, prior)
    return t.directional(dots[:, 0, 0], dots[:, 1, 1], rho)


def dependent(x, frame, prior):
    # The same mean-axis scores used by the common probe decision are sufficient.
    shared = t.g.dot(x, frame.shared)
    diagonal = (x * frame.axes).sum(-1)
    off = frame.axes.sum(0).norm() * shared - diagonal
    dots = torch.stack([diagonal[:, 0], off[:, 0], off[:, 1], diagonal[:, 1]], 1).view(
        -1, 2, 2
    )
    return dots, direct(dots, prior)


def screen(x, axes, prior):
    n = len(x)
    p, z = (x * axes).sum(-1).unbind(1)
    same = (p > 0) == (z > 0)
    guess = p > 0
    amb = (~same).nonzero().flatten()
    counts = [int(same.sum()), 0, 0, 0]
    if len(amb) == 0:
        return guess, counts, 0
    c = axes[0] @ axes[1]
    # The negative-source term needs the second command under axis 0;
    # the positive-source term needs the first under axis 1.
    left = interval(x[amb, 1], z[amb], c)
    right = interval(x[amb, 0], p[amb], c)
    a = (1 - prior[amb]) * torch.sinh(1.25 * p[amb])
    b = (1 + prior[amb]) * torch.sinh(1.25 * z[amb])
    done, sign = certify(a, b, left, right)
    guess[amb[done]] = sign[done]
    counts[1] = int(done.sum())
    remain = (~done).nonzero().flatten()
    first = torch.log(left[1][remain] / left[0][remain]) >= torch.log(
        right[1][remain] / right[0][remain]
    )
    for choose_left in (True, False):
        i = remain[first == choose_left]
        if not len(i):
            continue
        row, axis = (1, 0) if choose_left else (0, 1)
        value = torch.cosh(1.25 * t.g.dot(x[amb[i], row], axes[axis]))
        missing = right if choose_left else left
        bounds = (missing[0][i], missing[1][i])
        pair = ((value, value), bounds) if choose_left else (bounds, (value, value))
        sure, ans = certify(a[i], b[i], *pair)
        guess[amb[i[sure]]] = ans[sure]
        counts[2] += int(sure.sum())
        j = i[~sure]
        if len(j):
            other = torch.cosh(1.25 * t.g.dot(x[amb[j], 1 - row], axes[1 - axis]))
            known = value[~sure]
            u, v = (known, other) if choose_left else (other, known)
            guess[amb[j]] = a[j] * u + b[j] * v > 0
            counts[3] += len(j)
    assert sum(counts) == n
    return guess, counts, int(first.sum())


def trial(seed, angle):
    root = seed + 300000 + 100000 * (angle // 30)
    axes = t.geometry(seed, angle)
    table, _ = t.f.tables(t.f.observations(root + 20000, axes[0], 0.125), "symmetric")
    train, _, labels = t.world(root + 30000, 2048, axes)
    frame = t.basis(train, labels)
    data, ask, truth = t.world(root + 50000, 1024, axes, True)

    def probe():
        return t.r.choose(data, frame.shared, table, ask)

    limited = probe()
    choice, counts, left = screen(data.x, frame.axes, limited.r)
    companion = probe()
    recovered, y = dependent(data.x, frame, companion.r)
    reference = probe()
    assert t.b.restored(limited, reference) and t.b.restored(companion, reference)
    dots = data.x @ frame.axes.T
    expected = direct(dots, reference.r)
    err = max((dots - recovered).abs().max().item(), (y - expected).abs().max().item())
    assert (
        err < t.g.TOL
        and torch.equal(choice, expected > 0)
        and torch.equal(y > 0, choice)
    )
    n = len(choice)
    return {
        "max_error": err,
        "hits": int((choice == truth.y).sum()),
        "rows": n,
        "stage_counts": counts,
        "left_first": left,
        "common_probe_dots": 2 * n,
        "full_after_probe": 4 * n,
        "screen_after_probe": 2 * n + counts[2] + 2 * counts[3],
        "screen_squared_norms": 2 * (n - counts[0]),
        "screen_interval_checks": n - counts[0] + sum(counts[2:]),
        "dependent_after_probe": 2 * n,
        "dependent_scalar_recoveries": 2 * n,
        "mismatches": int((choice != (expected > 0)).sum()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                q: t.b.combine([trial(s, q) for s in range(5101901, 5101909)])
                for q in (0, 30, 60)
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
