"""R8012. Optimize two-action mixtures using only observed audit and support bins."""

import numpy as np
import rtm_repair_memowitnessbound_policy as p
from rtm_repair_memomix_policy import ERROR
from rtm_repair_memomix_score import events
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = p.io, p.PINS
LOCK = "66bca06f58b4e2bcc305c897baa0747a8f87cc4fd95dd864a2795038a52be26f"
COMMIT = "6142d83a8f2f5dc030510f5613e6f94530134523"
DEST = p.file(8012, "score")


def gains(contrast):
    i, j = np.indices((13, 13))
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    current = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    new = law(12, ERROR)
    # Integrate the latent error rates and truth before the decision.
    diff = []
    for s in (0, 1):
        joint = events(s)
        signed = joint[..., 1, 0] - joint[..., 1, 1]
        block = np.einsum("ija,kq,aqhb->ijkhb", current, new, signed, optimize=True)
        diff.append(block / (2 * len(RATES) * len(ERROR)))
    prob = np.stack(diff, -1)
    return np.einsum(
        "ijkhbs,mijhbscr->mijkscr", prob, contrast[:, profile], optimize=True
    )


def table(delta, action, retain):
    if delta.shape != (2, 13, 13, 13, 2, 3, 8) or not np.isfinite(delta).all():
        raise ValueError("Expected valid weighted contrasts")
    realized = np.einsum("mijkscr,ijkscu->mru", delta, action[..., :2], optimize=True)
    counts = np.maximum(0, delta.sum(5)).sum((1, 2, 3, 4))
    witness = np.maximum(0, delta).sum((1, 2, 3, 4, 5))
    results = np.concatenate(
        (
            retain[..., None],
            retain[..., None] + realized,
            (retain + counts)[..., None],
            (retain + witness)[..., None],
        ),
        axis=-1,
    )
    if (
        (counts > witness + 1e-12).any()
        or (realized[..., 0] > witness + 1e-12).any()
        or (realized[..., 1] > counts + 1e-12).any()
    ):
        raise ArithmeticError("Infeasible bound")
    return results


def evaluate(x, y, z):
    out = table(gains(z["contrast"]), x["action"], y["summary"][..., 4])
    np.testing.assert_allclose(
        out[..., :3], y["summary"][..., [4, 0, 1]], atol=1e-12, rtol=0
    )
    summary = y["summary"]
    limits = np.stack(
        (
            summary[:, 0, 1] + 0.005,
            summary[:, 0, 1:].max(-1) + 0.005,
            summary[:, 1:7].max((1, 2)) + 0.02,
        ),
        -1,
    )
    possible = out[:, 0, 4, None] + 1e-12 >= limits
    improvement = (y["groups"][..., 0] - y["groups"][..., 1]).mean(2)
    contrast = (improvement[..., 0] - improvement[..., 6])[..., None]
    return {
        "table": out,
        "limits": limits,
        "possible": possible,
        "difference": contrast,
        "adjusted": adjusted(contrast),
    }


def report():
    if PINS[8011] != LOCK:
        raise ValueError("Changed decision classes")
    x = io.load(p.cal.DEST, PINS[8008])
    y = io.load(p.cal.file(8009, "score"), PINS[8009])
    z = io.load(p.DEST, LOCK)
    return {
        "run": 8012,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8008, 8009, 8011)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Model, reader, retain/calibrated/audit/counts bound/counts and witness bound. Limits compare audit, best simple, best competing reader. Difference is calibration gain on internal minus gain on ridge per field.",
    }, evaluate(x, y, z)


if __name__ == "__main__":
    io.save(DEST, *report())
