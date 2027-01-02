"""R7137. Reconstruct the learned readout and physical writes in all 19 stages."""

import numpy as np
import rtm_repair_farbank_check as paired
import rtm_repair_reliant_audit as prior
from rtm_repair_orientfit_check import features
from rtm_repair_reliant_check import physical


def _signals(data, slot, values):
    beta = prior._read(data, "beta", (20,))
    # Flipping either support reverses all three agreement statistics. With
    # only one support, the pooled projection remains but agreement is unknown.
    orientation = np.array([1, 1, -1, -1, 0, 0, 0, 0])
    evidence = orientation[:, None, None] * features(data["gram"])[slot]
    x = np.concatenate([values, -values[4:6]])
    interactions = np.tile(x, (1, 1, 3)) * evidence
    design = np.concatenate([x, prior._vote(x), interactions], axis=-1)
    return np.tanh((design @ beta) / 2)


def _read_errors(raw, slot, values, weights, signal, old, votes):
    read, weight, strength = prior._stages(values, weights, signal[:6], votes, slot)
    rows = [*range(13), 9, 10, 5, 5, 3, 5]
    read, weight, strength = read[rows], weight[rows], strength[rows]
    read[13:15] *= -1
    strength[13:15] = signal[6:]
    strength[16:18] = old
    errors = []
    for key, expected in (("read", read), ("weight", weight), ("strength", strength)):
        actual = prior._read(raw, key, expected.shape)
        error = np.max(abs(actual - expected))
        if actual[:3].any() or error > (0 if key == "weight" else 1e-8):
            raise ValueError(f"Invalid {key} reconstruction: {error}")
        errors.append(error)
    return np.asarray(errors)


def _write_errors(data, raw):
    def panel(rows):
        result = dict(raw)
        for key in paired._STAGED:
            value = raw.get(key)
            if not isinstance(value, np.ndarray) or value.shape[:1] != (19,):
                raise ValueError(f"Expected all 19 stages for {key}")
            result[key] = value[rows]
        return result

    # Map the three final interventions onto the matching sites in the earlier
    # physical verifier. Keep every recorded strength and signed change intact.
    base = panel(slice(13))
    reversed_single = panel([*range(9), 13, 14, 11, 15])
    traditional = panel([0, 1, 2, 17, 4, 16, *range(6, 12), 18])
    return np.maximum.reduce(
        [
            physical(data, base),
            paired._extra_writes(data, base, reversed_single),
            physical(data, traditional),
        ]
    )


def audit(data, raw):
    """Verify both readouts, choices, single-support votes and two restorations."""
    slot, labels = prior._routes(data)
    values, weights = prior._memory(data, slot, labels)
    votes, legacy, controls = prior._decide(values, weights[:, slot])
    signal = _signals(data, slot, values)
    reads = _read_errors(raw, slot, values, weights, signal, legacy[0], votes)
    writes = _write_errors(data, raw)
    logits = prior._read(raw, "logits", (19, 128, 2, 2))
    diff = logits[..., 0] - logits[..., 1]
    margin = diff[..., 0] - diff[..., 1]
    top = prior._vote(margin)

    def calibrated(score):
        changes = prior._FACTORS[:, None] * score
        return prior._vote((margin[:3, None] + changes).reshape(12, 128))

    neutral = prior._hidden(raw["hidden"], data["order"], labels[slot])
    clean = np.vstack(
        [
            top[:6],
            prior._vote(values[0].T),
            controls[0],
            prior._vote(neutral),
            calibrated(signal[0]),
            prior._vote(signal[0]),
            top[16:18],
            calibrated(legacy[0]),
        ]
    )
    damaged = np.concatenate([top[5:11, None], controls[:, [0, 1, 6, 7]]], axis=1)
    restore = np.asarray(
        [
            np.max(np.abs(logits[[15, 18]] - logits[5])),
            np.count_nonzero(top[[15, 18]] != top[5]),
        ]
    )
    return clean, damaged, reads, writes, top[13:15], restore, signal
