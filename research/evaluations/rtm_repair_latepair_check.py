"""R7191. Audit late-only interventions and rebuild all 68 signed decisions."""

import numpy as np
import rtm_repair_querybank_verify as original
from rtm_repair_querybank_check import reconstruct
from rtm_repair_reliant_audit import _vote
from rtm_repair_tagbank_check import _read
from rtm_repair_widefusion_check import extra

_REPEATED = (
    "labels",
    "marker",
    "part",
    "agree",
    "episode",
    "strength",
    "read",
    "weight",
)
_OFF = ("early", "caseDelta", "caseDot", "delta", "dot")
_LATE = ("late", "lateDelta", "lateDot")
_STAGED = (*_REPEATED, *_OFF, *_LATE, "logits")


def _prefix(raw):
    base = dict(raw)
    base.pop("drop", None)
    for key in _STAGED:
        arr = raw.get(key)
        if (
            not isinstance(arr, np.ndarray)
            or arr.shape[:1] != (44,)
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Expected a complete trace for {key}")
        base[key] = arr[:20]
    ordinary = _read(raw, "ordinaryError", (24,), "f")
    if (ordinary < 0).any():
        raise ValueError("Negative bypass discrepancy")
    for key in ("ordinaryFirst", "ordinaryLast"):
        _read(raw, key, (24,), "iu")
    return base


def _reuse(raw, base, d, local):
    # The checked neutral reads already include the group-two-only change.
    reference = [7, 8, 9, 10] * 5 + [18, 7, 18, 7]
    for key in _REPEATED:
        tol = 0 if key in ("labels", "marker", "weight") else 1e-9
        if not np.allclose(raw[key][20:], base[key][reference], atol=tol, rtol=0):
            raise ValueError(f"Mismatched memory state for {key}")
    for key in _OFF:
        if raw[key][20:].any():
            raise ValueError(f"Unexpected upstream change in {key}")
    first = original.expanded(d, local)
    expected = np.concatenate((first, first[reference]))
    seen = _read(raw, "drop", (44, 128), "f")
    if (abs(seen) > 1).any() or abs(seen - expected).max() > 1e-8:
        raise ValueError("Incorrect cosine ablation")


def _late(raw, u, d, agree, gated, local):
    # Only relation scores are in canonical order. Query projections already
    # have the sign of the displayed options.
    relation = u[..., None] * np.array([1, -1])
    learned = d[..., None] * np.array([1, -1])
    ed = agree * (1 - abs(learned))
    fused = (relation + gated, learned + ed)
    controls = np.concatenate(
        (relation - gated, learned, learned + ed, learned - ed, agree)
    )
    repeats = []
    for panel in fused:
        repeats.extend([np.where(local[:, None], panel[1], panel[0]), panel[0]])
    expected = np.concatenate((controls, repeats))
    actual, length, projection = [raw[k][20:, ..., 0] for k in _LATE]
    if (
        any(raw[k].dtype != np.float64 for k in _LATE)
        or (abs(actual) > 1 + 1e-12).any()
        or abs(actual - expected).max() > 1e-8
        or (length < 0).any()
        or length[actual == 0].any()
        or projection[actual == 0].any()
        or abs(length - 0.02 * abs(expected)).max() > 1e-6
        or abs(projection - 0.02 * expected).max() > 1e-6
    ):
        raise ValueError("Invalid late signal, relative length or projection")
    return ed


def _scores(raw, local):
    x = raw["logits"].astype(float)
    spread = x[..., 0] - x[..., 1]
    margin = spread[..., 0] - spread[..., 1]
    votes = _vote(margin)
    tickets = np.arange(128)
    for stage, clean, reversed_pair in ((40, 6, 15), (42, 28, 29)):
        for idx, target in (
            (stage, np.where(local, reversed_pair, clean)),
            (stage + 1, clean),
        ):
            if abs(x[idx] - x[target, tickets]).max() > 0.002 or not np.array_equal(
                votes[idx], votes[target, tickets]
            ):
                raise ValueError("Local inversion or restoration mismatch")
    return margin[0], votes[20:40].reshape(5, 4, 128).swapaxes(0, 1)


def check(data, raw):
    """Reject invalid captures and return 4 × 68 × 128 ternary votes."""
    base = _prefix(raw)
    _, first, checks, _, _ = original.audit(data, base)
    if (checks[:3] > 0.002).any() or checks[3:].any():
        raise ValueError("Invalid original intervention or ordinary bypass")
    _, u, d, direct = extra(data, base)
    _, agree, gated = reconstruct(
        base["hidden"],
        data["order"],
        data["historyIndex"][:, 3],
        base["labels"][7:11],
        u,
    )
    local = data["index"][:, 0] == 2
    _reuse(raw, base, d, local)
    ed = _late(raw, u, d, agree, gated, local)
    off, measured = _scores(raw, local)
    mean = (agree[..., 0] - agree[..., 1]) / 2
    e = (ed[..., 0] - ed[..., 1]) / 2
    gains = np.array([1, 4, 16, 64])[:, None]
    controls = np.concatenate(
        (
            (d + e)[:, None],
            e[:, None],
            off + gains * (d + e)[:, None],
            off + gains * e[:, None],
            (off + 16 * d)[:, None] + gains * e[:, None],
            mean[:, None],
            off + gains * mean[:, None],
        ),
        axis=1,
    )
    return np.concatenate((first, direct, measured, _vote(controls)), axis=1)
