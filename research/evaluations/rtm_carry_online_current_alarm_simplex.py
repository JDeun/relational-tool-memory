"""R2357–2358. Bound shared convex mixtures by subdivision of coefficient space."""

import numpy as np

EPS = 1e-10
LIMIT = 32767


def compress(basis, offset, gain, flips, w):
    """Pool gain by the observable prefix, keeping slot 4 as a forced continuation."""
    assert gain.shape == (*flips.shape, 4)
    assert offset.shape == (*flips.shape, 3) and basis.shape[:-1] == offset.shape
    assert all(np.isfinite(a).all() for a in (basis, offset, gain, w))
    h, p = flips.shape
    nodes = []
    parents = None
    for t in range(3):
        keys = np.arange(h)[:, None] * 8 + (flips % (2 ** (t + 1)))
        _, first, idx = np.unique(keys.ravel(), return_index=True, return_inverse=True)
        a = basis[:, :, t].reshape(h * p, -1)
        z = offset[:, :, t].ravel()
        np.testing.assert_allclose(a, a[first][idx], rtol=0, atol=EPS / 16)
        np.testing.assert_allclose(z, z[first][idx], rtol=0, atol=EPS / 16)

        def total(slot, idx=idx):
            return np.bincount(idx, weights=(gain[..., slot] * w).ravel())

        nodes.append((a[first], z[first], total(t), parents[first] if t else None))
        parents = idx
    return nodes, total(3)


def envelope(tree, vertices, eps=EPS):
    """Each level may favor a different vertex, so the optimum is optimistic."""
    nodes, later = tree
    best = -1.0
    edge = None
    for a, z, now, parent in reversed(nodes):
        v = a @ vertices.T
        lo = v.min(-1)
        hi = v.max(-1)
        stop = z + 2 * np.tanh(hi) >= -eps
        wait = z + 2 * np.tanh(lo) < eps
        assert (stop | wait).all()
        # Bisect a high-impact sign boundary. The bound does not rely on this heuristic.
        priority = np.where(stop & wait, (hi - lo) * abs(now - later), -1.0)
        i = priority.argmax()
        if priority[i] > best and hi[i] > lo[i]:
            edge = (int(v[i].argmin()), int(v[i].argmax()))
            best = priority[i]
        choice = np.where(stop, np.where(wait, np.maximum(now, later), now), later)
        if parent is not None:
            later = np.bincount(parent, weights=choice)
    return float(choice.sum()), edge


def divide(vertices, edge):
    i, j = edge
    assert i != j
    mid = (vertices[i] + vertices[j]) / 2
    for k in edge:
        child = vertices.copy()
        child[k] = mid
        yield child


def search(tree, n, limit=LIMIT):
    stack = [(np.eye(n), 0)]
    count = 0
    closed = 0
    depth = 0
    upper = -np.inf
    while stack and count < limit:
        vertices, d = stack.pop()
        depth = max(depth, d)
        count += 1
        u, edge = envelope(tree, vertices)
        if count == 1:
            root = u
        if u < -1e-13:
            closed += 1
            upper = max(upper, u)
            continue
        witness = None
        for row in vertices:
            value, _ = envelope(tree, row[None], 0.0)
            if value > 1e-13:
                witness = {"coeff": row.tolist(), "gain": value}
                break
        if witness or edge is None or d >= 48:
            return {
                "status": "feasible" if witness else "unresolved",
                "witness": witness,
                "nodes": count,
                "closed": closed,
                "depth": depth,
                "root": root,
            }
        stack.extend((child, d + 1) for child in divide(vertices, edge))
    result = {
        "status": "unresolved" if stack else "excluded",
        "nodes": count,
        "closed": closed,
        "depth": depth,
        "root": root,
    }
    if not stack:
        assert 2 * closed == count + 1
        result["upper"] = upper
    return result
