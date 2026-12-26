"""R6794. Verify the two attention-conditioned writes before scoring outcomes."""

import json

import numpy as np
import rtm_repair_pivot_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6794, "verify")
ARMS = (
    "internal",
    "off",
    "empty",
    "noFirst",
    "fixed",
    "episode",
    "relation",
    "bad",
    "restored",
    "soft",
    "sharp",
    "hard",
    "conditional",
)
PATHS = (2, 2, 16)
HEADS = 8
DISPLAYS = (96, HEADS)
EQUAL = np.testing.assert_array_equal
LOGIT_TOL = 1e-3
MASS_TOL = 1e-6
MARGIN_TOL = 1e-8


def _numeric(a, shape):
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(
            "Expected finite floating-point array with registered dimensions"
        )
    return a.astype(np.float64, copy=False)


def _mass(a):
    m = _numeric(a, (96, 2, HEADS))
    if (m < 0).any() or (m > 1 + MASS_TOL).any() or (m.sum(1) > 1 + MASS_TOL).any():
        raise ValueError("Invalid option masses")
    return m + 1e-12


def _mixture(alpha, first, second):
    # Separate source contributions rather than the equivalent sum/difference.
    left = 0.5 * (1 + alpha)
    right = 0.5 * (1 - alpha)
    if (left < 0).any() or (right < 0).any():
        raise ValueError("Negative read weight")
    np.testing.assert_allclose(left + right, 1.0, rtol=0, atol=1e-15)
    return left * first - right * second


def _controls(history, focus, alpha, derivative, empty):
    x, y = history.sum(-1).transpose(4, 0, 1, 2, 3)
    if np.max(np.abs([x, y])) > 1 + MASS_TOL:
        raise ValueError("History outside signed range")
    s = np.stack((np.tanh(focus / 2), np.tanh(2 * focus), np.sign(focus)))
    direct = _mixture(s[..., None, None, None], x, y)
    # The derivative already incorporates the displayed A/B orientation. Compute
    # each placement before subtracting in canonical option order.
    w = _mixture(
        alpha[..., None, None, None],
        np.repeat(x, 2, 0)[:, None],
        np.repeat(y, 2, 0)[:, None],
    )
    displayed = empty + np.einsum("dh,dhcpt->dcpt", derivative, w)
    conditional = 0.5 * (displayed[::2] - displayed[1::2])
    return np.concatenate((direct, conditional[None]))


def verify(history, focus, order, a, archived):
    """Audit a single backbone. A failed check prevents publication of a pass."""
    history = _numeric(history, (48, *PATHS, 2, 2))
    focus = _numeric(focus, (48,))
    archived = _numeric(archived, (96, 2))
    if order.dtype.kind not in "iu" or order.shape != (96,):
        raise ValueError("Missing display positions")
    EQUAL(order, np.tile([0, 1], 48))
    logits = _numeric(a["logits"], (9, 96, *PATHS, 2))
    margin = _numeric(a["margin"], (13, 48, *PATHS))
    live = _numeric(a["live"], (4, 3, 2))
    if (live < 0).any() or live.max() > LOGIT_TOL:
        raise ValueError("Live logits or mass replay exceeded tolerance")
    off = logits[1, :, 0, 0, 0]
    base_error = np.abs(off - archived).max()
    if base_error > LOGIT_TOL:
        raise ValueError("Base logits differ from archived backbone")
    # An empty history cannot make the output depend on a path or condition.
    for index in (1, 2):
        first = logits[index, :, :1, :1, :1]
        EQUAL(logits[index], np.broadcast_to(first, logits[index].shape))

    base, read = _mass(a["massBase"]), _mass(a["massRead"])
    # tanh(delta log-odds / 2) independently via positive cross-products.
    left, right = read[:, 0] * base[:, 1], read[:, 1] * base[:, 0]
    expected = (left - right) / (left + right)
    alpha = _numeric(a["alpha"], DISPLAYS)
    alpha_error = np.max(np.abs(expected - alpha))
    if alpha_error > MARGIN_TOL:
        raise ValueError("Read weights do not match attention changes")
    derivative = _numeric(a["derivative"], DISPLAYS)
    relation = _numeric(a["relationRatio"], (96,))
    value = _numeric(a["valueRatio"], DISPLAYS)
    projected = _numeric(a["orthogonality"], (96,))
    norm_error = np.array(
        [
            np.max(np.abs(relation - 0.05 * np.abs(np.repeat(np.tanh(2 * focus), 2)))),
            np.max(np.abs(value - 0.05)),
        ]
    )
    if (
        (relation < 0).any()
        or norm_error.max() > MASS_TOL
        or (projected < 0).any()
        or projected.max() > 1e-4
    ):
        raise ValueError("Unexpected write magnitude or answer alignment")

    raw = logits[..., 0] - logits[..., 1]
    balanced = 0.5 * (raw[:, ::2] - raw[:, 1::2])
    controls = _controls(history, focus, alpha, derivative, raw[2])
    rebuilt = np.concatenate((balanced, controls))
    margin_error = np.max(np.abs(rebuilt - margin), axis=(1, 2, 3, 4))
    if margin_error.max() > MARGIN_TOL:
        raise ValueError("Recorded decisions differ from reconstructed margins")
    EQUAL(np.sign(margin[:9]), np.sign(balanced))
    EQUAL(logits[0], logits[8])
    EQUAL(np.sign(margin[0]), np.sign(margin[8]))
    return {
        "liveError": live.max((0, 1)),
        "baseError": base_error,
        "alphaError": alpha_error,
        "normError": norm_error,
        "orthogonality": projected.max(),
        "marginError": margin_error,
        "restoreError": np.abs(logits[0] - logits[8]).max(),
        "restored": np.asarray(True),
        "changed": np.count_nonzero(np.sign(margin[0]) != np.sign(margin[7])),
        "alphaMean": alpha.mean(),
        "passed": np.asarray(True),
    }


def report():
    if tuple(src.ARMS) != ARMS or tuple(src.MODELS) != ("qwen", "gemma"):
        raise ValueError("Unexpected reader or model order")
    data = io.load(src.DEST, PINS[6791])
    if data["history"].shape != (2, 48, *PATHS, 2, 2) or data["focus"].shape != (2, 48):
        raise ValueError("Invalid shared inputs")
    rows = []
    for j, name in enumerate(src.MODELS):
        n = 6792 + j
        path = src.file(n, name)
        reference = (
            io.ROOT / f"rtm-autoresearch-{6774 + j}-prefix-repair-cautious-{name}.json"
        )
        a = io.load(path, PINS[n])
        archive = io.load(reference, PINS[6774 + j])
        record = json.loads(path.read_text())
        earlier = json.loads(reference.read_text())
        if (
            record["run"] != n
            or record["name"] != name
            or record["registration"] != REG
            or record["revision"] != earlier["revision"]
            or tuple(record["arms"]) != ARMS
            or PINS[6791] not in record["sources"]
        ):
            raise ValueError("Backbone or reader provenance mismatch")
        rows.append(
            verify(
                data["history"][j],
                data["focus"][j],
                data["order"],
                a,
                archive["logits"][:96],
            )
        )
    return {
        "run": 6794,
        "registration": REG,
        "sources": [PINS[n] for n in (6774, 6775, 6791, 6792, 6793)],
        "models": src.MODELS,
        "arms": ARMS,
        "layout": (
            "Model first. Maximum live errors in logits and option masses, maximum archived off-logit "
            "error, cross-product attention reconstruction error, relation and value norm errors, "
            "maximum absolute projected cosine, and per-arm margin errors. RestoreError is the maximum "
            "raw logit difference after correction. Restored requires equality of raw logits and balanced actions. "
            "Changed counts action changes after one source is reversed. AlphaMean is the signed mean."
        ),
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
