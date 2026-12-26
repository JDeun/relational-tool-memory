"""R7173. Rebuild the tag writes and check both last-token interventions."""

import numpy as np
from rtm_repair_tagbank_check import _episodes, _read, _states

_TAG = (20, 128, 2, 4)
_TOKEN = (20, 128, 2, 1)
ERRORS = (
    "axis",
    "caseDelta",
    "caseDot",
    "early",
    "late",
    "delta",
    "dot",
    "lateDelta",
    "lateDot",
    "local",
    "restored",
)


def _tags(raw, block, order, receipt):
    tokens = _read(raw, "tokens", (128, 2), "iu")
    history = _read(raw, "historyTokens", (64, 3), "iu")
    pos = _read(raw, "positions", (128, 2, 5), "iu")
    ids = _read(raw, "tagIds", (3,), "iu")
    if (
        (history <= 0).any()
        or (history != history[:, :1]).any()
        or (tokens <= 0).any()
        or (tokens[:, 0] != tokens[:, 1]).any()
        or (pos[..., 0] <= 0).any()
        or (pos[..., 1:] <= pos[..., :-1]).any()
        or (pos[:, :, -1] >= tokens - 1).any()
        or (pos[:, 0] != pos[:, 1]).any()
        or (ids < 0).any()
        or np.unique(ids).size != 3
    ):
        raise ValueError("Unpaired prompts or invalid marker positions")
    clean = receipt[order][:, None] * np.array([[1], [-1]])
    signs = np.broadcast_to(clean, _TAG).copy()
    signs[[8, 12, 15]] *= -1
    for v in (0, 1):
        signs[[9 + v, 13 + v, 16 + v]] *= np.where(order[:, None] % 2 == v, -1, 1)
    signs[18, block // 2 == 2] *= -1
    if not np.array_equal(_read(raw, "labels", _TAG, "if"), signs):
        raise ValueError("Unexpected displayed labels")
    visible = np.full(_TAG, ids[0], dtype=ids.dtype)
    visible[1] = ids[clean]
    if not np.array_equal(_read(raw, "marker", _TAG, "iu"), visible):
        raise ValueError("Incorrect visible marker")
    return signs[3]


def _axis(raw, width):
    head = _read(raw, "head", (2, width), "f").astype(float)
    gain = _read(raw, "gain", (width,), "f").astype(float)
    axis = _read(raw, "axis", (width,), "f")
    step = (head[0] - head[1]) * gain
    length = np.linalg.norm(step)
    if axis.dtype != np.float64 or length < 1e-12 or not np.isfinite(length):
        raise ValueError("Invalid output direction")
    return np.max(abs(axis - step / length))


def _cases(raw, order, signs, bank, hidden):
    delta = _read(raw, "caseDelta", _TAG, "f")
    dot = _read(raw, "caseDot", _TAG, "f")
    off = np.arange(20) != 3
    if (delta < 0).any() or delta[off].any() or dot[off].any():
        raise ValueError("Unexpected historical marker change")
    errors = np.zeros(2)
    for start in range(0, 128, 16):
        rows = slice(start, start + 16)
        ids = order[rows, None]
        before = hidden[rows, :, :4].astype(float)
        offset = bank[ids, signs[rows]] - bank[ids, 0]
        after = (before + offset).astype(np.float32)
        if not np.isfinite(after).all():
            raise ValueError("Nonfinite edited example")
        change = after.astype(float) - before
        power = np.sum(before**2, axis=-1)
        direction = bank[ids, 1] - bank[ids, 2]
        length = np.sqrt(np.sum(change**2, axis=-1) / power)
        projection = np.sum(change * direction, axis=-1) / power
        errors = np.maximum(
            errors,
            (
                np.max(abs(delta[3, rows] - length)),
                np.max(abs(dot[3, rows] - projection)),
            ),
        )
    return errors


def _signals(raw, block):
    # Same labels must give the same upstream reads. Only stage 1 displays
    # different tokens, which can change hidden projections on that stage.
    refs = np.array([7] * 7 + [7, 8, 9, 10] * 2 + [8, 9, 10, 7, 7])
    for name, tail in (
        ("strength", ()),
        ("read", (4,)),
        ("weight", (4,)),
        ("part", (2, 2)),
        ("agree", (2, 1)),
        ("episode", (2, 1)),
    ):
        group = np.arange(16) // 2 if name == "weight" else block // 2
        values = _read(raw, name, (20, len(group), *tail), "f")
        lookup = np.broadcast_to(refs[:, None], (20, len(group))).copy()
        if name in ("part", "agree", "episode"):
            lookup[1] = 1
        lookup[18, group == 2] = 8
        if np.max(abs(values - values[lookup, np.arange(len(group))])) > 1e-9:
            raise ValueError(f"Inconsistent stage routing for {name}")
    u = raw["strength"][:, :, None, None] * np.array([[1], [-1]])
    e = raw["episode"]
    early = np.zeros(_TOKEN)
    early[[2, 7, 8, 9, 10, 18, 19]] = e[[2, 7, 8, 9, 10, 18, 19]]
    early[4] = -e[4]
    early[5] = raw["agree"][5]
    late = u.copy()
    late[:3] = 0
    late[[6, 15, 16, 17]] += e[[6, 15, 16, 17]]
    return early, late


def _write(raw, name, expected, scale, length, projection):
    signal = _read(raw, name, _TOKEN, "f")
    delta = _read(raw, length, _TOKEN, "f")
    dot = _read(raw, projection, _TOKEN, "f")
    inactive = expected == 0
    if (
        any(x.dtype != np.float64 for x in (signal, delta, dot))
        or (abs(signal) > 1 + 1e-12).any()
        or (delta < 0).any()
        or signal[inactive].any()
        or dot[inactive].any()
        or delta[inactive].any()
    ):
        raise ValueError(f"Invalid {name} update")
    # The captured summaries at the two last-token sites are relative to
    # each site's own pre-write length and include the FP32 rounding step.
    step = expected * scale
    return (
        np.max(abs(signal - expected)),
        np.max(abs(delta - abs(step))),
        np.max(abs(dot - step)),
    )


def _local(raw, block):
    logits = _read(raw, "logits", (20, 128, 2, 2), "f").astype(float)
    reference = np.stack(
        (logits[np.where(block // 2 == 2, 8, 7), np.arange(128)], logits[7])
    )
    measured = logits[18:20]

    def choices(x):
        margin = (x[..., 0, 0] - x[..., 0, 1]) - (x[..., 1, 0] - x[..., 1, 1])
        return np.where(abs(margin) <= 1e-12, 0, np.sign(margin))

    if not np.array_equal(choices(reference), choices(measured)):
        raise ValueError("Local reversal or restoration changed a choice")
    return np.max(abs(reference - measured), axis=(1, 2, 3))


def physical(data, raw):
    """Return maximum absolute errors in the order given by ERRORS."""
    block, order, receipt = _episodes(data)
    signs = _tags(raw, block, order, receipt)
    bank, hidden = _states(raw)
    early, late = _signals(raw, block)
    a, b, c = _write(raw, "early", early, 0.04, "delta", "dot")
    d, e, f = _write(raw, "late", late, 0.02, "lateDelta", "lateDot")
    errors = np.array(
        [
            _axis(raw, bank.shape[-1]),
            *_cases(raw, order, signs, bank, hidden),
            a,
            d,
            b,
            c,
            e,
            f,
            *_local(raw, block),
        ]
    )
    if (
        not np.isfinite(errors).all()
        or errors[0] > 1e-10
        or (errors[1:9] > 1e-6).any()
        or (errors[9:] > 0.002).any()
    ):
        raise ValueError(f"Incorrect write or local restoration {errors}")
    return errors
