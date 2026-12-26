"""R7163. Score fixed and calibrated trust rules over independent control histories."""

import numpy as np
import rtm_repair_causeuse_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7163, "score")
LOCK = "1b5386b91f1db9a927d87b3d7fdaf5b15f5ef35a7744c586629ca19fe353ba62"
COMMIT = "a78c5b6d840e4a02c93a225cf05f66e024d0a9c4"
GAPS = ("one", "bestFixed", "blind", "bestOriginal", "bestLate", "bestExternal")


def expectations(bank, state, mass, index, passed, readers):
    if (
        bank.shape != (2, 4, readers, 128)
        or not np.isin(bank, (-1, 0, 1)).all()
        or state.shape != (17, 4, 2, 2, 2, 7, 16)
        or not np.isin(state, np.arange(4)).all()
        or (state[..., :5, :] != state[:1, ..., :5, :]).any()
        or mass.shape != (2, 5, 5, 17)
        or (mass < 0).any()
        or not np.allclose(mass.sum(-1), 1, atol=p.EPS, rtol=0)
        or index.shape != (128, 3)
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid controls or response bank")
    slot = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced slots")
    hit = (1 + bank * (1 - 2 * index[:, 2])) / 2
    rate = np.array([0.8, 0.2])
    c = p.cal.GRID[:, None, None]
    channel = (1 - c) * np.outer(rate, rate) + c * np.diag(rate)
    joint = (p.cal.MIX / 100)[:, None, :, None, None] * channel[None, :, None]
    weights = np.zeros((5, 5, 17, 7))
    weights[:, :, 0, :5] = 1
    weights[:, :, :, 5:] = np.moveaxis(mass, 0, -1)
    scores = []
    errors = []
    for k in range(16):
        # Route ticket outcomes through each decision first, then integrate
        # over the two target responses and the separate calibration count.
        px = state[..., k]
        selected = np.take(hit[..., slot == k].mean(-1), px, axis=1)
        weighted = np.tensordot(
            joint, selected.mean(axis=3), axes=((2, 3, 4), (2, 3, 4))
        )
        scores.append(np.einsum("icmkpr,ickp->icmpr", weighted, weights))
        wrong = (px == 1) + 0.5 * (px >= 2)
        w = np.tensordot(joint, wrong.mean(axis=2), axes=((2, 3, 4), (1, 2, 3)))
        errors.append((w * weights).sum(2))
    return np.stack(scores), np.mean(errors, axis=0)


def evaluate(bank, state, mass, index, passed):
    panel, wrong = expectations(bank, state, mass, index, passed, 25)

    def contrast(subset):
        z = panel[subset].mean(axis=(0, 2))
        residual = z[..., 23]
        competitors = np.stack(
            [
                residual[..., 1],
                residual[..., :5].max(-1),
                residual[..., 5],
                z[..., 0].max(-1),
                z[..., 24].max(-1),
                z[..., 1:23].max((-2, -1)),
            ],
            -1,
        )
        return residual[..., 6, None] - competitors

    delta = contrast(np.ones(16, bool))
    leave = np.stack([contrast(np.arange(16) // 2 != g) for g in range(8)])
    risk = wrong[0].mean(0)
    safe = risk[1] - risk[6] >= 0.01 - p.EPS and risk[6] <= risk[:5].min() + p.EPS
    accepted = (
        (delta[0] >= 0.01 - p.EPS)
        & (leave[:, 0].min(0) > p.EPS)
        & passed[:, None]
        & safe
    )
    return {
        "mean": panel.mean(0),
        "wrong": wrong,
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7162] != LOCK:
        raise ValueError("Changed calibration or memory edits")
    policy = io.load(p.DEST, LOCK)
    data = io.load(p.panel.src.DEST, PINS[7153])
    passed = io.load(p.panel.src.file(7158, "verify"), PINS[7158])["passed"]
    mass = io.load(p.cal.file(7160, "score"), PINS[7160])["mass"]
    result = evaluate(policy["bank"], policy["state"], mass, data["index"], passed)
    return {
        "run": 7163,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7153, 7158, 7160, 7162)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "grid": p.cal.GRID.tolist(),
        "layout": "Accuracy by actual mixture, error persistence, model, policy and reader. Wrong label rate counts both labels. Contrasts use equal weights over persistence before picking controls. Calibration adds 32 response observations per target panel for the last two rules. Trusted uses known assignments on those controls.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
