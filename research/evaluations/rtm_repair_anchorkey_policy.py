"""R6979. Decode two display orders under locked histories without scoring targets."""

import numpy as np
import rtm_repair_anchorkey_data as src
import rtm_repair_anchortrust_policy as trust

io, PINS = src.io, src.PINS
old = trust.old
read = old.read
DEST = src.file(6979, "policy")


def paired(logits, plane):
    # Last two dimensions represent the two orders and A/B (or u,v).
    if (
        logits.shape != plane.shape
        or logits.shape[-2:] != (2, 2)
        or not all(np.isfinite(v).all() for v in (logits, plane))
    ):
        raise ValueError("Invalid paired evidence")
    x = logits.astype(float)
    margin = x[..., 0] - x[..., 1]
    return read.vote(margin[..., 0] - margin[..., 1]), np.sign(
        plane[..., 0, :] - plane[..., 1, :]
    ).astype(np.int8)


def predictions(run, grid):
    i = np.arange(1024)
    d, u, z = read.layer.rows(64).T
    index = read.base.unpack(i).astype(int)
    given = np.column_stack((u, u * z))
    roles, signals = [], []
    for name in src.MODES:

        def both(k, name=name):
            count = 8 if name in ("blank", "keyOnly") else 1
            a = run[name + k]
            if a.shape != (1024 // count, 2):
                raise ValueError("Bad capture")
            a = np.repeat(a, count, axis=0)
            return np.stack([a, a[i ^ 14]], axis=1)

        role, signal = paired(both("Logits"), both("Plane"))
        roles.append(role)
        signals.append(signal)
    roles, signals = np.stack([*roles, roles[0]]), np.stack([*signals, signals[0]])
    choices = []
    for h in grid:
        k = i ^ int(h < 0)
        r = roles[:, k]
        b = signals[:, k].copy()
        if h < 0:
            b[..., 1] *= -1
        b[3:] = given
        value = old.judge(b, r, d, h)
        choices.append((read.vote(value)[:, index], r[:, index], b[:, index]))
    return tuple(np.stack(x, axis=1) for x in zip(*choices, strict=True))


def check_archive(run, status):
    """Reconstruct all content keys and per-mode write sizes from the capture."""
    means, axes = (run[k].astype(float) for k in ("means", "axes"))
    if means.shape[0] != 8 or axes.shape != (2, means.shape[1]):
        raise ValueError("Unexpected content dimensions")
    np.testing.assert_allclose(axes @ axes.T, np.eye(2), rtol=0, atol=1e-6)
    # Solve the least squares problem independently of the CUDA projection.
    x = means - means.mean(0)
    residual = x - np.linalg.lstsq(axes.T, x.T, rcond=None)[0].T @ axes
    expected = residual / np.linalg.norm(residual, axis=1, keepdims=True)
    np.testing.assert_allclose(run["keys"], expected, rtol=0, atol=1e-6)
    for mode in (*src.MODES, "physical"):
        active = mode not in ("blank", "keyOnly")
        keyed = mode not in ("blank", "noKey")
        size = np.hypot(status * active, 0.08 * keyed)
        np.testing.assert_allclose(run[mode + "StatusChange"], size, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            run[mode + "Change"], 0.08 * active, rtol=0, atol=1e-6
        )


def physical(run):
    logits, planes = run["physicalLogits"], run["physicalPlane"]
    if logits.shape != (4, 128, 2) or run["ordinaryError"].shape != (6,):
        raise ValueError("Missing replay rows")
    role, bits = paired(logits.reshape(4, 64, 2, 2), planes.reshape(4, 64, 2, 2))
    d = run["physicalState"][:, ::2, 0]
    choice = read.vote(old.judge(bits, role, d, 1))
    changes = np.array(
        [
            abs(logits[-1] - logits[0]).max(),
            abs(planes[-1] - planes[0]).max(),
            run["ordinaryError"].max(),
            (run["ordinaryFirst"] != run["ordinaryLast"]).sum(),
            (role[0] != role[3]).sum(),
            (choice[0] != choice[3]).sum(),
            (role[0] != role[1]).sum(),
            (choice[0] != choice[1]).sum(),
            (role[0] != role[2]).sum(),
            (choice[0] != choice[2]).sum(),
        ]
    )
    return choice, role, changes


def report():
    data = io.load(src.DEST, PINS[6976])
    grid = io.load(trust.DEST, PINS[6973])["grid"]
    records = []
    for n, m in enumerate(src.MODELS, 6977):
        run = io.load(src.file(n, m), PINS[n])
        check_archive(run, (0.05, 0.01)[n - 6977])
        if not np.array_equal(run["physicalKey"][0, ::2], data["pair"]):
            raise ValueError("Incorrect initial binding")
        records.append((*predictions(run, grid), *physical(run)))
    choice, role, bits, output, tool, checks = (
        np.stack(x) for x in zip(*records, strict=True)
    )
    passed = (checks[:, :3].max(1) <= 0.002) & (checks[:, 3:6].sum(1) == 0)
    return {
        "run": 6979,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6973, 6976, 6977, 6978)],
        "methods": src.METHODS,
        "layout": "Model, method, R6973 grid, order, strong side, polarity, ticket, z. Role + selects displayed first. Bits append u and u*z. Physical outputs by model, four steps and ticket. Checks: restored logit and plane errors, ordinary logit and top changes, restored role and setting changes, swapped role and setting changes, wrong z role and setting changes.",
    }, {
        "grid": grid,
        "choice": choice,
        "role": role,
        "bits": bits,
        "physicalChoice": output,
        "physicalRole": tool,
        "checks": checks,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
