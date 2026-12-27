"""PARROTFISH. Reversing one observation versus restoring the original basis.

S = [L^T, theta]. An orthogonal change S -> R S preserves mu and P, but
need not preserve a raw read with the same (unrotated) query. Every correction
is an independent fork of the original eight-record history.
"""

import json

import rtm_repair_memodaydory_needlefish as nf
import torch

TOL = 1e-9
POSITIONS = (0, 3, 7)
COUNT = 8


def schedule(base, n):
    rows = [
        dict(
            zip(
                ("coefficients", "inputs", "reports", "query"),
                range(b, b + 4),
                strict=True,
            )
        )
        for b in range(base, base + 10 * n, 10)
    ]
    ids = [v for row in rows for v in row.values()]
    if len(ids) != len(set(ids)) or not all(base <= s < base + 1000 for s in ids):
        raise ValueError("invalid seeds")
    return rows


def data(seeds, n):
    coeff = nf.rand(nf.rng(seeds["coefficients"]), n, 3)
    inputs = nf.rand(nf.rng(seeds["inputs"]), n, COUNT, 3)
    record = nf.encode(inputs, coeff, nf.rng(seeds["reports"]))
    q = nf.rand(nf.rng(seeds["query"]), n, 3)
    if nf.D != torch.float64 or nf.SIGMA != 0.5:
        raise ArithmeticError("expected FP64 and standard deviation 1/2")
    return list(zip(record.x.unbind(1), record.y.unbind(1), strict=True)), q / q.norm(
        dim=1, keepdim=True
    )


def write(state, observations):
    saved = []
    for x, y in observations:
        args = nf.params(state, x, y)
        saved.append(args)
        state = nf.delta(state, *args)
    return state, saved


def unwind(state, saved):
    """Exact algebraic inverse in the original key basis, latest first."""
    for key, beta, value in reversed(saved):
        state = nf.delta(state, key, -beta / (1 - beta), value)
    return state


def remove_current(state, x, y):
    """Express the observation as if written last, in the current basis.

    A last write scales z=L^T x by alpha=sigma/d without turning the key.
    From the post-write norm t recover alpha^2=1-t^2/sigma^2 and use the
    same unit key with inverse gate 1-1/alpha. The value is (1+alpha)y/t.
    """
    z = nf.mv(state[:, :, :3], x)
    radius = z.norm(dim=1)
    square = (radius / nf.SIGMA).square()
    if not (square < 1).all():
        raise ValueError("invalid downdate")
    alpha = (1 - square).sqrt()
    safe = torch.where(radius > 0, radius, 1)
    key = z / safe[:, None]
    inverse = -square / (alpha * (1 + alpha))
    val = torch.zeros_like(state[:, 0])
    val[:, 3] = (1 + alpha) * y / safe
    return nf.delta(state, key, inverse, val)


def batch(observations):
    x = torch.stack([item[0] for item in observations], 1)
    y = torch.stack([item[1] for item in observations], 1)
    precision = torch.eye(3, dtype=nf.D) + (x.mT @ x) / nf.SIGMA**2
    rhs = nf.mv(x.mT, y) / nf.SIGMA**2
    return torch.linalg.solve(precision, rhs.unsqueeze(-1)).squeeze(
        -1
    ), torch.linalg.inv(precision)


def align(state, ref):
    """Obtain the orthogonal map from the first three columns alone."""
    u, _, vh = torch.linalg.svd(ref[:, :, :3] @ state[:, :, :3].mT)
    rotation = u @ vh
    return rotation @ state, rotation


def differences(state, reference, q):
    if not torch.isfinite(state).all():
        raise ArithmeticError("nonfinite state")
    mu, cov = nf.decode(state)
    baseline, p = nf.decode(reference)
    aligned, rotation = align(state, reference)
    raw = nf.sign(nf.mv(state.mT, q))
    raw_ref = nf.sign(nf.mv(reference.mT, q))
    mean = nf.sign(nf.dot(mu, q))
    mean_ref = nf.sign(nf.dot(baseline, q))
    out = {
        "tools": len(q),
        "theta_sign_diff": int((raw[:, 3] != raw_ref[:, 3]).sum()),
        "any_raw_sign_diff": int((raw != raw_ref).any(1).sum()),
        "mean_sign_diff": int((mean != mean_ref).sum()),
        "theta_vs_mean_sign_diff": int((raw[:, 3] != mean).sum()),
        "aligned_theta_sign_diff": int(
            (nf.sign(nf.dot(aligned[:, :, 3], q)) != raw_ref[:, 3]).sum()
        ),
    }
    for name, diff in (
        ("S", state - reference),
        ("mu", mu - baseline),
        ("P", cov - p),
        ("aligned", aligned - reference),
        ("orthogonal", rotation.mT @ rotation - torch.eye(3, dtype=nf.D)),
    ):
        worst = diff.abs().flatten(1).amax(1)
        out[name + "_max"] = float(worst.max())
        out[name + "_above"] = int((worst > TOL).sum())
    out["posterior_above"] = int(
        (
            ((mu - baseline).abs().amax(1) > TOL) | ((cov - p).abs().amax((1, 2)) > TOL)
        ).sum()
    )
    return out


def compare(records, q, index, final, saved):
    x, y = records[index]
    suffix = records[index + 1 :]
    kept = records[:index] + suffix
    initial = nf.init(len(q))
    deleted, _ = write(initial, kept)
    restored, _ = write(initial, records)
    if not nf.equal(restored, final):
        raise ArithmeticError("reference replay")
    # Check both reference states without using the recurrent update.
    check = {}
    for name, s, history in (("delete", deleted, kept), ("reapply", restored, records)):
        check[name] = max(
            float((a - b).abs().max())
            for a, b in zip(nf.decode(s), batch(history), strict=True)
        )
    direct = remove_current(final, x, y)
    appended = nf.observe(direct, x, y)
    # Deliberately stale control: reverse the original key at the wrong
    # position, then undo this edit with the exact same stored parameters.
    stale = unwind(final, [saved[index]])
    stale_redo = nf.delta(stale, *saved[index])
    prefix = unwind(final, saved[index:])
    rewind, tail = write(prefix, suffix)
    before = unwind(rewind, tail)
    redo, _ = write(before, records[index:])
    arms = {
        "replay": (deleted, restored),
        "current": (direct, appended),
        "stored": (stale, stale_redo),
        "rewind": (rewind, redo),
    }
    return {
        "batch_max": check,
        "arms": {
            name: {
                "delete": differences(a, deleted, q),
                "reapply": differences(b, restored, q),
            }
            for name, (a, b) in arms.items()
        },
    }


def environment(seeds, n):
    records, q = data(seeds, n)
    final, saved = write(nf.init(n), records)
    return {
        "seeds": seeds,
        "by_index": {str(i): compare(records, q, i, final, saved) for i in POSITIONS},
    }


def aggregate(rows, index):
    items = [r["by_index"][str(index)] for r in rows]
    out = {}
    for name in items[0]["arms"]:
        out[name] = {}
        for phase in ("delete", "reapply"):
            per = [item["arms"][name][phase] for item in items]
            out[name][phase] = {
                key: (max if key.endswith("_max") else sum)(entry[key] for entry in per)
                for key in per[0]
            }
    return {
        "batch_max": {
            phase: max(item["batch_max"][phase] for item in items)
            for phase in ("delete", "reapply")
        },
        "arms": out,
    }


def study():
    rows = [environment(seeds, 128) for seeds in schedule(2502001, 8)]
    return {
        "rows": rows,
        "by_index": {str(i): aggregate(rows, i) for i in POSITIONS},
        "tolerance": TOL,
        "independent_tools": 8 * 128,
        "note": "Indices are separate edits on the same tools. Replay deletes or inserts at the original position. Current reconstructs a last-write key and appends the removed observation. Stored uses stale forward parameters for deletion and reinsertion. Rewind reverses the affected suffix and rewrites it. Sign differences compare to replay, except theta_vs_mean compares raw and decoded reads within a route. Alignment is a diagnostic fit on L^T only. Batch errors independently check the replay reference.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
