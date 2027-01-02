"""Label-free control checks for the held-out slope trial."""

import re

import numpy as np
from rtm_repair_memodaydory_bridge_detail import _heads
from rtm_repair_memodaydory_bridge_score import _rule
from rtm_repair_memodaydory_digit_score import observed
from rtm_repair_memodaydory_recall_check import _array, _same


def _masks(raw, records):
    rows = np.asarray(records)
    if (
        rows.shape not in ((32, 3), (8, 4, 3))
        or rows.dtype.kind != "U"
        or not all(s.strip() for s in rows.flat)
    ):
        raise ValueError("Expected 32 question and report triples")
    rows = rows.reshape(32, 3).tolist()
    shared, near, boundary = observed(rows)
    pattern = re.compile(r"[0-9]+ (?:ms|min|cm|s)(?![a-zA-Z])")
    signal, numeric = [], []
    for q, a, b in rows:
        numeric.append(any(c.isdigit() for c in q))
        if any(len(pattern.findall(t)) != 1 for t in (a, b)):
            raise ValueError("Expected a single quantity per report")
        if numeric[-1]:
            signal.append(pattern.findall(a) != pattern.findall(b))
        else:
            signal.append(pattern.sub("<>", a) != pattern.sub("<>", b))
    for key, values in (
        ("shared", shared),
        ("near", near),
        ("boundary", boundary),
        ("signal", signal),
        ("numeric", numeric),
    ):
        flags = _array(raw.get(key), (8, 4), key, np.bool_)
        if not np.array_equal(flags, np.reshape(values, (8, 4))):
            raise ValueError(f"Incorrect {key} mask")


def _early(raw, relation, theta):
    r, o = _heads(raw["h42"][0].reshape(64, -1), relation, theta)
    score, orientation = raw["raw"][9], raw["orientation"][9]
    errors = {}
    for name, expected, actual in (
        ("Raw", r, score),
        ("Orientation", o.reshape(8, 8), orientation),
    ):
        if not np.allclose(expected, actual, atol=2e-5, rtol=2e-6):
            raise ValueError(f"Invalid early {name}")
        errors[f"maxEarly{name}Error"] = float(np.max(abs(expected - actual)))
    for key in ("raw", "orientation", "gate"):
        _same(raw[key][9], raw[key][2], f"shared {key}")
    gate = np.where(abs(score) >= 0.25, np.clip(score, -1, 1), np.float32(0))
    if not np.array_equal(gate, raw["gate"][9]):
        raise ValueError("Invalid early gate")
    peer = np.arange(8) ^ 1
    strong = abs(orientation) >= 0.25
    repeated = np.repeat(gate, 2, axis=1)
    sent = ~strong & strong[:, peer] & (repeated != 0)
    pending = ~(strong | sent)
    if not np.array_equal(strong, raw["strong"][9]) or not np.array_equal(
        sent, raw["sent"][9]
    ):
        raise ValueError("Incorrect early route")
    tail = raw["tail"][9]
    if tail[~pending].any():
        raise ValueError("Early exit has a final margin")
    # Compaction changes GEMM shapes. Compare to full margins with a rounding
    # allowance but use the actual stored FP32 continuation for the bit audit.
    expected, actual = raw["tail"][0][pending].astype(float), tail[pending]
    diff = abs(expected - actual)
    if (diff > 2e-4 * (1 + abs(expected))).any():
        raise ValueError("Inconsistent compact continuation")
    bits = np.where(strong, orientation > 0, tail > 0)
    bits[sent] = ((orientation[:, peer] > 0) ^ (repeated > 0))[sent]
    if not np.array_equal(bits, raw["bits"][9]):
        raise ValueError("Incorrect early bits")
    return {
        **errors,
        "strong": int(strong.sum()),
        "sent": int(sent.sum()),
        "pending": int(pending.sum()),
        "maxCompactError": float(diff.max(initial=0)),
        "compactSignChanges": int(((expected > 0) != (actual > 0)).sum()),
    }


def verify(raw, relation, theta, records):
    """Verify arms 0, 1, 9, 10 and exact restoration on removing the writer."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected capture arrays")
    states = raw.get("h42")
    if type(states) is not np.ndarray or states.ndim != 4 or not states.shape[-1]:
        raise ValueError("Expected layer-42 states")
    width = states.shape[-1]
    _array(relation, (2 * width + 2,), "relation")
    _array(theta, (width + 1,), "theta")
    _array(raw.get("probe"), (8, 8), "probe")
    for key in ("h42", "delta"):
        _array(raw.get(key), (11, 8, 8, width), key)
    for key in ("bits", "strong", "sent"):
        _array(raw.get(key), (11, 8, 8), key, np.bool_)
    for key in ("orientation", "amplitude", "final", "tail"):
        _array(raw.get(key), (11, 8, 8), key)
    for key in ("raw", "gate"):
        _array(raw.get(key), (11, 8, 4), key)
    _masks(raw, records)
    if not np.all(states.view(np.uint32) == states[0].view(np.uint32)):
        raise ValueError("Different pre-write captures")
    for key in ("strong", "sent", "orientation"):
        if raw[key][[0, 1, 10]].any():
            raise ValueError(f"Unexpected control {key}")
    for key in ("raw", "gate"):
        if raw[key][[0, 8, 10]].any():
            raise ValueError(f"Unexpected control {key}")
    if raw["delta"][[0, 3, 8, 9, 10]].any() or raw["amplitude"][[0, 1, 8, 9, 10]].any():
        raise ValueError("Unexpected control write")
    for j in (0, 1, 3, 8, 9):
        _same(raw["tail"][j], raw["final"][j], f"control adjustment {j}")
    for j in (3, 8, 10):
        _same(raw["tail"][j], raw["tail"][0], f"base parity {j}")
    for j in (0, 1, 3, 8, 10):
        if not np.array_equal(raw["bits"][j], raw["final"][j] > 0):
            raise ValueError(f"Incorrect decision {j}")
    enabled = raw["signal"] & ~raw["numeric"]
    grouped = raw["shared"] | raw["near"]
    base = raw["tail"][0].reshape(8, 4, 2)
    shifted = np.where(enabled[..., None], base + np.float32(0.4), base)
    expected = np.where(grouped[..., None], shifted.mean(-1, keepdims=True), shifted)
    _same(raw["final"][10], expected.reshape(8, 8), "category control")
    return {
        "verified": True,
        "arms": [0, 1, 9, 10],
        "removedExact": True,
        "categoryOffsets": int(enabled.sum()),
        "averagedPairs": int(grouped.sum()),
        **_rule(raw),
        **_early(raw, relation, theta),
    }
