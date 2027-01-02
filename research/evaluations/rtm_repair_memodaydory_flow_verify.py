"""Independent, label-free NumPy audit of the eight flow interventions."""

import numpy as np
from rtm_repair_memodaydory_bridge_check import (
    _array,
    _evidence,
    _polarity,
    _require,
    _unit,
)

ARMS = tuple(range(11, 19))
PROJECTED = (12, 13, 14)
WRITES = (11, 15, 17, 18)
FULL_TAIL = {11: 17, 12: 0, 13: 0, 14: 0, 16: 0, 18: 2}


def _check(raw, relation, theta, params):
    _require(
        isinstance(raw, dict) and isinstance(params, dict),
        "Expected capture and parameter dictionaries",
    )
    h = raw.get("h42")
    _require(type(h) is np.ndarray and h.ndim == 4 and h.shape[-1] > 0, "Invalid h42")
    d = h.shape[-1]
    _array(relation, (2 * d + 2,), np.float32, "relation")
    _array(theta, (d + 1,), np.float32, "theta")
    for name in ("vector", "direct", "mean"):
        _array(params.get(name), () if name == "mean" else (d,), np.float32, name)
    _require(
        abs(np.linalg.norm(params["vector"].astype(float)) - 1) <= 2e-7, "Nonunit write"
    )
    for key in ("h42", "post", "delta"):
        _array(raw.get(key), (19, 8, 8, d), np.float32, key)
    for key in ("orientation", "score", "amplitude", "tail", "change", "final"):
        _array(raw.get(key), (19, 8, 8), np.float32, key)
    for key in ("strong", "sent", "pending", "bits"):
        _array(raw.get(key), (19, 8, 8), np.bool_, key)
    for key in ("raw", "gate", "soft"):
        _array(raw.get(key), (19, 8, 4), np.float32, key)
    _require(
        np.all(h.view(np.uint32) == h[0].view(np.uint32)), "Unequal pre-write states"
    )
    for key in ("orientation", "raw", "amplitude"):
        arms = [
            j
            for j in ARMS
            if key == "orientation" or (j != 16 and (j != 18 or key == "raw"))
        ]
        _require(np.all(raw[key][arms] == raw[key][11]), f"Unequal {key}")


def _error(actual, expected, name, eps=2e-5):
    ref = expected.astype(float)
    diff = np.abs(actual.astype(float) - ref)
    _require(
        np.isfinite(diff).all() and np.all(diff <= eps * (1 + np.abs(ref))),
        f"Mismatch {name}",
    )
    return float(diff.max(initial=0))


def _gates(raw, j):
    r = raw["raw"][j]
    if j == 16:
        _require(not r.any(), "Erase retained a relation")
    hard = np.where(abs(r) >= 0.25, np.clip(r, -1, 1), np.float32(0))
    _require(np.array_equal(hard, raw["gate"][j]), f"Hard gate {j}")
    soft = hard.copy()
    if j != 18:
        weak = abs(r) < 0.25
        soft[weak] = 4 * r[weak] * abs(r[weak])
    _require(np.array_equal(soft, raw["soft"][j]), f"Soft gate {j}")
    return soft


def _route(raw, j):
    score = raw["score"][j]
    r = raw["raw"][j].repeat(2, axis=1)
    peer = np.arange(8) ^ 1
    strong = (np.abs(score) >= 0.25) & (j != 17)
    # A subthreshold relation can affect a write but cannot transfer a bit.
    sent = ~strong & strong[:, peer] & (np.abs(r) >= 0.25)
    pending = ~(strong | sent)
    for name, mask in (("strong", strong), ("sent", sent), ("pending", pending)):
        _require(np.array_equal(raw[name][j], mask), f"{name} {j}")
    tail = raw["tail"][j]
    change = raw["change"][j]
    _require(not tail[~pending].any(), f"Unexpected stopped tail {j}")
    final = tail.copy()
    edited = pending & (change != 0)
    final[edited] += change[edited]
    _require(np.array_equal(raw["final"][j], final), f"Final margin {j}")
    bits = np.where(pending, final > 0, score > 0)
    bits[sent] = ((score[:, peer] > 0) ^ (r > 0))[sent]
    _require(np.array_equal(raw["bits"][j], bits), f"Bits {j}")
    return pending


def verify(raw, relation, theta, params):
    """Check arms 11..18 against saved states, with no labels or model execution.

    Routing uses the measured FP32 score. A near-threshold disagreement
    between physical and projected reads is reported independently of the
    numeric tolerance, as are sign changes under compacted continuation.
    """
    _check(raw, relation, theta, params)
    h = raw["h42"][0]
    x = h.astype(float)
    vector = params["vector"]
    head = theta.astype(float)
    orientation, relation_score, cap, _ = _evidence(h, relation.astype(float), head)
    proxy = _unit(x) @ params["direct"].astype(float)
    errors = {
        "maxRawError": _error(raw["raw"][11], relation_score, "relation"),
        "maxOrientationError": _error(
            raw["orientation"][11], orientation, "orientation"
        ),
    }
    details = {}
    signs = 0
    for j in ARMS:
        gate = _gates(raw, j)
        polarity = _polarity(raw["orientation"][j], gate)
        expected = (cap * np.abs(gate[..., None]) * polarity).reshape(8, 8)
        a = raw["amplitude"][j]
        _require(not a[expected == 0].any(), f"Inactive amplitude {j}")
        amplitude_error = _error(a, expected, f"amplitude {j}", 2e-6)

        delta = raw["delta"][j]
        post = h.copy()
        if j in WRITES:
            correction = a[..., None] * vector
            if j == 15:
                correction = -correction
            _require(np.array_equal(delta, correction), f"Write {j}")
            active = a != 0
            post[active] += correction[active]
        else:
            _require(not delta.any(), f"Unexpected write {j}")
        _require(
            np.array_equal(raw["post"][j].view(np.uint32), post.view(np.uint32)),
            f"Post state {j}",
        )
        # The independent scalar reference explicitly materializes the ideal
        # FP64 displaced state. Physical arms instead read their FP32 state.
        read = (
            x + a[..., None].astype(float) * vector
            if j in PROJECTED
            else post.astype(float)
        )
        expected_score = _unit(read) @ head[:-1] + head[-1]
        score_error = _error(raw["score"][j], expected_score, f"score {j}")
        change = raw["change"][j]
        change_error = 0.0
        if j in (13, 14):
            offset = a * (params["mean"] if j == 13 else proxy)
            _require(not change[a == 0].any(), f"Inactive change {j}")
            change_error = _error(change, offset, f"offset {j}")
        else:
            _require(not change.any(), f"Unexpected offset {j}")

        pending = _route(raw, j)
        measurements = {
            "maxAmplitudeError": amplitude_error,
            "maxScoreError": score_error,
            "maxChangeError": change_error,
            "activeRows": int((a != 0).sum()),
            "writtenRows": int((delta != 0).any(-1).sum()),
            "pendingRows": int(pending.sum()),
        }
        if j in FULL_TAIL:
            current = raw["tail"][j][pending]
            reference = raw["tail"][FULL_TAIL[j]][pending]
            flips = int(((current > 0) != (reference > 0)).sum())
            signs += flips
            measurements.update(
                fullReference=FULL_TAIL[j],
                compactSignChanges=flips,
                maxTailError=_error(current, reference, f"tail {j}", 2e-4),
            )
        details[str(j)] = measurements

    strong, sent, pending, bits = (
        raw[name] for name in ("strong", "sent", "pending", "bits")
    )
    mismatch = (strong[11] != strong[12]) | (sent[11] != sent[12])
    early = ~(pending[11] | pending[12])
    return {
        **errors,
        "verified": True,
        "prewriteIdentical": True,
        "arms": details,
        "compactSignChanges": signs,
        "exitMismatches": int(mismatch.sum()),
        "pendingMismatches": int((pending[11] != pending[12]).sum()),
        "earlyBitMismatches": int((early & (bits[11] != bits[12])).sum()),
        "maxLearnedScalarScoreGap": float(
            abs(raw["score"][11].astype(float) - raw["score"][12]).max()
        ),
    }
