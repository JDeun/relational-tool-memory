"""R6802. Verify calibrated source weights, signed pairs and receipt counts."""

import json

import numpy as np
import rtm_repair_centered_data as src
import rtm_repair_centered_traces as audit
import rtm_repair_pivot_verify as prior

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6802, "verify")
ARMS = (
    "internal",
    "prior",
    "calibrated",
    "paired",
    "flat",
    "off",
    "empty",
    "episode",
    "relation",
    "bad",
    "restored",
    "soft",
    "sharp",
    "hard",
    "conditional",
)
PAIRED = (0, 3, 4, 7, 8, 9, 10)
PATHS = prior.PATHS
EQUAL = np.testing.assert_array_equal
TOL = 1e-8


def counts(selected, reply):
    """Check one selected source per paid step and exactly 360 paid steps per path."""
    if (
        selected.shape != (2, *PATHS, 720)
        or reply.shape != selected.shape
        or selected.dtype.kind != "i"
        or reply.dtype.kind != "i"
        or not np.isin(selected, [-1, 0, 1]).all()
        or not np.isin(reply, [-1, 0, 1]).all()
        or not np.array_equal(selected == -1, reply == -1)
    ):
        raise ValueError("Invalid per-step receipt record")
    checked = (selected >= 0).sum(-1)
    if not (checked == 360).all():
        raise ValueError("Wrong check budget")
    return checked


def _attention(a, focus):
    base, read = prior._mass(a["massBase"]), prior._mass(a["massRead"])
    left, right = read[:, 0] * base[:, 1], read[:, 1] * base[:, 0]
    alpha = (left - right) / (left + right)
    alpha_error = np.max(np.abs(prior._numeric(a["alpha"], prior.DISPLAYS) - alpha))
    derivative = prior._numeric(a["derivative"], prior.DISPLAYS)
    weights = np.abs(derivative)
    if (weights.sum(-1) == 0).any():
        raise ValueError("Undefined conditional attention average")
    weights /= weights.sum(-1, keepdims=True)
    z = np.repeat(np.tanh(focus / 2), 2)
    # Compute the weighted pairwise differences rather than subtracting a saved mean.
    deviation = ((alpha[:, :, None] - alpha[:, None, :]) * weights[:, None, :]).sum(-1)
    expected = z[:, None] + 0.5 * (1 - abs(z[:, None])) * deviation
    beta = prior._numeric(a["beta"], prior.DISPLAYS)
    beta_error = np.max(np.abs(beta - expected))
    weighted_error = np.max(np.abs((beta * weights).sum(-1) - z))
    if max(alpha_error, beta_error, weighted_error) > TOL or (np.abs(beta) > 1).any():
        raise ValueError("Wrong calibrated mixing rule or weighted mean")
    norms = prior._numeric(a["relationRatio"], (96,))
    values = prior._numeric(a["valueRatio"], prior.DISPLAYS)
    cosine = prior._numeric(a["orthogonality"], (96,))
    errors = np.array(
        [
            np.max(np.abs(norms - 0.05 * np.repeat(abs(np.tanh(2 * focus)), 2))),
            np.max(np.abs(values - 0.05)),
        ]
    )
    if (
        (norms < 0).any()
        or errors.max() > prior.MASS_TOL
        or (cosine < 0).any()
        or cosine.max() > 1e-4
    ):
        raise ValueError("Unexpected write norm or answer alignment")
    return {
        "alphaError": alpha_error,
        "betaError": beta_error,
        "weightedError": weighted_error,
        "normError": errors,
        "orthogonality": cosine.max(),
        "alphaMean": alpha.mean(),
        "betaMean": beta.mean(),
    }


def _balance(v):
    # Bring the original first option into the same position on both displays.
    return 0.5 * (
        (v[::2, ..., 0] - v[::2, ..., 1]) + (v[1::2, ..., 1] - v[1::2, ..., 0])
    )


def verify(history, focus, order, a, archived):
    """Reconstruct decisions for one backbone before opening target utilities."""
    history = prior._numeric(history, (48, *PATHS, 2, 2))
    focus = prior._numeric(focus, (48,))
    archived = prior._numeric(archived, (96, 2))
    if order.dtype.kind not in "iu" or order.shape != (96,):
        raise ValueError("Unexpected placement layout")
    EQUAL(order, np.tile([0, 1], 48))
    live = prior._numeric(a["live"], (4, 3, 2))
    off = prior._numeric(a["off"], (96, 2))
    empty = prior._numeric(a["empty"], (96, 2))
    logits = prior._numeric(a["logits"], (7, 2, 96, *PATHS, 2))
    margin = prior._numeric(a["margin"], (len(ARMS), 48, *PATHS))
    base_error = np.max(np.abs(off - archived))
    if (live < 0).any() or max(base_error, live.max()) > prior.LOGIT_TOL:
        raise ValueError("Full replay or reference logits differ")
    stats = _attention(a, focus)
    EQUAL(logits[0], logits[6])
    fallback = (history.sum(-1) == 0).all(-1)
    expected = np.empty_like(margin)
    for i, raw in ((5, off), (6, empty)):
        expected[i] = _balance(raw)[:, None, None, None]
    expected[1] = _balance(logits[1, 0])
    expected[2] = _balance(logits[0, 0])
    for raw, index in zip(logits, PAIRED, strict=True):
        # Balance the placements before canceling the two polarities.
        odd = 0.5 * (_balance(raw[0]) - _balance(raw[1]))
        expected[index] = np.where(fallback, expected[5], odd)
    # A symmetric first-order difference cancels the original answer bias.
    controls = prior._controls(
        history, focus, a["beta"], a["derivative"], np.zeros((96, *PATHS))
    )
    expected[11:14] = controls[:3]
    expected[14] = np.where(fallback, expected[5], controls[3])
    margin_error = np.abs(expected - margin).max(axis=(1, 2, 3, 4))
    if margin_error.max() > TOL:
        raise ValueError(
            "Signed contrasts or control margins could not be reconstructed"
        )
    EQUAL(np.sign(expected[:11]), np.sign(margin[:11]))
    EQUAL(np.sign(margin[0]), np.sign(margin[10]))
    return {
        **stats,
        "liveError": live.max((0, 1)),
        "baseError": base_error,
        "marginError": margin_error,
        "restoreError": np.abs(logits[0] - logits[6]).max(),
        "restored": np.asarray(True),
        "fallback": fallback.sum(),
        "changed": np.count_nonzero(np.sign(margin[0]) != np.sign(margin[9])),
        "passed": np.asarray(True),
    }


def report():
    if tuple(src.MODELS) != ("qwen", "gemma") or tuple(src.ARMS) != ARMS:
        raise ValueError("Incorrect arm or model order")
    data = io.load(src.file(6799, "data"), PINS[6799])
    if data["history"].shape != (2, 48, *PATHS, 2, 2) or data["focus"].shape != (2, 48):
        raise ValueError("Missing evidence or query focus")
    checked = counts(data["selected"], data["reply"])
    w = io.load(src.file(6798, "stream"), PINS[6798])
    parts = io.load(
        io.ROOT / "rtm-autoresearch-6412-prefix-repair-reweight-channel.json",
        PINS[6412],
    )["part"]
    trace_error = audit.verify(w, data, parts)
    rows = []
    for j, name in enumerate(src.MODELS):
        ref = (
            io.ROOT / f"rtm-autoresearch-{6774 + j}-prefix-repair-cautious-{name}.json"
        )
        n = 6800 + j
        path = src.file(n, name)
        run = io.load(path, PINS[n])
        archive = io.load(ref, PINS[6774 + j])
        log = json.loads(path.read_text())
        if (
            log["run"] != n
            or log["name"] != name
            or log["registration"] != REG
            or log["revision"] != json.loads(ref.read_text())["revision"]
            or tuple(log["arms"]) != ARMS
            or PINS[6799] not in log["sources"]
        ):
            raise ValueError("Backbone or reader provenance mismatch")
        rows.append(
            verify(
                data["history"][j],
                data["focus"][j],
                data["order"],
                run,
                archive["logits"][192:288],
            )
        )
    return {
        "run": 6802,
        "registration": REG,
        "sources": [PINS[i] for i in (6412, 6774, 6775, 6798, 6799, 6800, 6801)],
        "models": src.MODELS,
        "arms": ARMS,
        "layout": (
            "Model first. TraceError bounds independently reconstructed weight error. Receipt counts by condition, population and path. Maximum "
            "replay errors for logits and masses, norm errors for relation and value, "
            "weight errors before and after calibration and in the weighted mean, "
            "and reconstructed margin error per arm. Fallback counts empty evidence "
            "pairs, changed counts action flips after corrupting the first source. "
            "Raw logits and actions must be identical after restoration."
        ),
    }, {
        "checked": checked,
        "traceError": trace_error,
        **{k: np.stack([row[k] for row in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
