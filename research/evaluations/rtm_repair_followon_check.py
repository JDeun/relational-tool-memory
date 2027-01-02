"""Independent CPU replay of the 19 baseline and 21 follow-on interventions."""

import numpy as np
import rtm_repair_freshtrust_check as baseline
from rtm_repair_farbank_check import _STAGED
from rtm_repair_reliant_audit import _vote

_STATES = (5, 6, 7, 8, 9, 10, 13, 14)
_SOURCE = np.array([*_STATES, *_STATES[1:], 11, 5, 5, 5, 5, 5])


def _first(raw):
    """Slice only staged fields so the original check sees its original shapes."""
    initial = dict(raw)
    for key in _STAGED:
        value = raw.get(key)
        if (
            not isinstance(value, np.ndarray)
            or value.shape[:1] != (40,)
            or value.dtype.kind not in "fiu"
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid 40-stage {key}")
        initial[key] = value[:19]
    for key in ("labels", "marker", "read", "weight", "strength"):
        if not np.array_equal(raw[key][19:], initial[key][_SOURCE]):
            raise ValueError(f"Changed {key} for the same assigned history")
    return initial


def _measure(before, norm, offset, contrast, gate):
    """Cap the displacement, apply the gate, then round the edited state to FP32."""
    length = np.linalg.norm(offset, axis=-1)
    scale = np.minimum(1.0, 0.1 * norm / np.maximum(length, 1e-12))
    step = offset * scale[..., None]
    edited = (before + step * gate[..., None]).astype(np.float32)
    if not np.isfinite(edited).all():
        raise ValueError("Nonfinite edited episode")
    change = edited.astype(float) - before
    relative = np.linalg.norm(change, axis=-1) / norm
    projected = (change * contrast).sum(axis=-1) / np.square(norm)
    return relative, projected


def _early(data, raw):
    bank = raw["bank"].astype(float)
    offsets = bank - bank[:, :1]
    # Average the four offsets for each tag separately, even if the current
    # intervention withholds one variant or flips its two assignments.
    means = offsets.reshape(16, 4, 3, -1).mean(1)
    centered = offsets - np.repeat(means, 4, axis=0)
    delta, dot = raw["delta"], raw["dot"]
    if (delta[19:] < 0).any() or delta[27:34].any() or dot[27:34].any():
        raise ValueError("Invalid early length or early update in a late-only trial")

    errors = np.zeros(2)
    for start in range(0, 128, 16):
        rows = slice(start, start + 16)
        episode = data["order"][rows, None].astype(int)
        before = raw["hidden"][rows, :, :4].astype(float)
        norm = np.linalg.norm(before, axis=-1)
        contrast = bank[episode, 1] - bank[episode, 2]
        for stage in (*range(19, 27), *range(34, 40)):
            signed = raw["labels"][stage, rows]
            tag = np.where(signed == -1, 2, signed).astype(int)
            table = offsets if stage == 37 else centered
            gate = np.ones((len(before), 1, 1))
            if stage != 38:
                gate -= np.abs(raw["strength"][stage, rows, None, None])
            inactive = (tag == 0) | (gate == 0)
            length = delta[stage, rows]
            projection = dot[stage, rows]
            if length[inactive].any() or projection[inactive].any():
                raise ValueError("Nonzero change to a withheld or disabled episode")
            rate, signed_change = _measure(
                before, norm, table[episode, tag], contrast, gate
            )
            errors = np.maximum(
                errors,
                [np.max(abs(length - rate)), np.max(abs(projection - signed_change))],
            )
    return errors


def _late(raw):
    # Stage 36 still uses the nominal signal for early gating.
    intended = 0.02 * raw["strength"][19:, :, None, None] * np.array([[1], [-1]])
    intended[36 - 19] = 0
    delta, dot = raw["lateDelta"][19:], raw["lateDot"][19:]
    if (delta < 0).any() or delta[intended == 0].any() or dot[intended == 0].any():
        raise ValueError("Invalid late length or nonzero change at zero strength")
    return np.array([np.max(abs(delta - abs(intended))), np.max(abs(dot - intended))])


def audit(data, raw):
    """Return the baseline audit, four additional write errors and 21 measured votes."""
    initial = baseline.audit(data, _first(raw))
    errors = np.concatenate([_early(data, raw), _late(raw)])
    if not np.isfinite(errors).all() or (errors > 2e-6).any():
        raise ValueError(f"Follow-on write mismatch: {errors}")
    logits = raw["logits"][19:].astype(float)
    gap = logits[..., 0] - logits[..., 1]
    return initial, errors, _vote(gap[..., 0] - gap[..., 1])
