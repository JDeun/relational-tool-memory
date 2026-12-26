"""R7071. Independent reconstruction of paired requests and physical writes."""

import unicodedata

import numpy as np
import rtm_repair_iodelta_bank as bank
import rtm_repair_iodelta_holdout as holdout
from rtm_repair_casetransfer_en import IO_EN
from rtm_repair_casetransfer_ko import IO_KO
from rtm_repair_casewrite_queries import DESCRIPTIONS
from rtm_repair_casewrite_tools import _run, library


def _field(prefix, name):
    return prefix + name.capitalize() if prefix else name


def _exact(data, key, expected):
    actual = data.get(key)
    if not isinstance(actual, np.ndarray) or not np.array_equal(actual, expected):
        raise ValueError(f"Incorrect {key}")


def _visible(group, value):
    if group == 7:
        return " ".join(f"U+{ord(c):04X}" for c in value)
    return value


def _unique(inputs):
    return {
        "".join(unicodedata.normalize("NFC", x).casefold().split())
        for x in np.asarray(inputs).flat
    }


def _panels(data):
    probes, observations = library()
    _exact(data, "inputs", probes)
    _exact(data, "outputs", observations)
    _exact(data, "signal", np.tile([[0, 1, 1, 1], [0, -1, -1, -1]], (8, 1, 1)))
    prior = _unique(probes) | _unique(np.asarray([IO_EN, IO_KO])[..., 0])
    canonical = np.array(list(np.ndindex(8, 2, 2, 2)))
    _exact(data, "receipt", 1 - 2 * canonical[:, 2])
    wording = set()
    for prefix, inputs, templates, seed in (
        ("history", bank.SUPPORT, bank.SUPPORT_TEXT, None),
        ("calibration", bank.CALIBRATION, bank.CALIBRATION_TEXT, 706621),
        ("", holdout.INPUTS, holdout.TEMPLATES, 706623),
    ):
        items = _unique(inputs)
        phrases = set(np.asarray(templates).flat)
        if len(items) != 32 or prior & items or len(phrases) != 4 or wording & phrases:
            raise ValueError("Repeated input or template")
        prior.update(items)
        wording.update(phrases)
        index = (
            canonical
            if seed is None
            else canonical[np.random.default_rng(seed).permutation(64)]
        )
        key = _field(prefix, "index")
        _exact(data, key, index)
        if data[key].dtype.kind not in "iu":
            raise ValueError("Expected integral indices")
        examples, prompts = [], []
        for g, lang, side, variant in index:
            x = inputs[g][lang][variant]
            y = _run(g, side, x)
            if y == _run(g, 1 - side, x):
                raise ValueError("Ambiguous paired example")
            examples.append((x, y))
            request = templates[lang][variant].format(
                x=_visible(g, x), y=_visible(g, y)
            )
            tail = (
                ("요청: " + request, "어떤 작업을 요청했나요?", "답:")
                if lang
                else (
                    "Request: " + request,
                    "Which operation was requested?",
                    "Answer:",
                )
            )
            a, b = DESCRIPTIONS[g]
            prompts.append(
                [
                    "\n".join((f"A. {first}", f"B. {second}", *tail))
                    for first, second in ((a, b), (b, a))
                ]
            )
        _exact(data, _field(prefix, "example"), examples)
        _exact(data, prefix or "prompt", prompts)


def _array(raw, name, shape, dtype):
    a = raw.get(name)
    if (
        not isinstance(a, np.ndarray)
        or a.shape != shape
        or a.dtype != dtype
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Invalid {name}")
    return a.astype(np.float64, copy=False)


def _length(x):
    size = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (size > 0).all():
        raise ValueError("Zero vector")
    return size


def _unit(x):
    return x / _length(x)


def _capture(raw, prefix, width):
    tokens = raw.get(_field(prefix, "tokens"))
    if (
        not isinstance(tokens, np.ndarray)
        or tokens.shape != (64, 2)
        or tokens.dtype.kind not in "iu"
        or (tokens <= 0).any()
        or (tokens[:, 0] != tokens[:, 1]).any()
    ):
        raise ValueError("Unpaired token counts")
    states = _array(raw, _field(prefix, "state"), (64, 2, width), np.float32)
    parts = _array(raw, _field(prefix, "parts"), (64, 3, width), np.float32)
    x, y, body = _unit(parts).transpose(1, 0, 2)
    return states, np.stack((_unit(y - x), y, body), axis=1)


def _scores(query, pair):
    # Difference in squared distances, scaled by squared prototype separation.
    positive, negative = pair[:, 0], pair[:, 1]
    denom = ((positive - negative) ** 2).sum(-1)
    if (denom < 4e-24).any():
        raise ValueError("Coincident prototypes")
    diff = ((query - negative) ** 2 - (query - positive) ** 2).sum(-1)
    return np.clip(diff / denom, -1, 1)


def _error(raw, key, expected, tolerance):
    stored = _array(raw, key, expected.shape, np.float64)
    error = np.max(np.abs(stored - expected))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"Inconsistent {key}")
    return error


def _panel_errors(data, raw, prefix, axis, means):
    group, lang = data[_field(prefix, "index")][:, :2].T
    state, keys = _capture(raw, prefix, axis.shape[-1])
    normal = _scores(keys, means[group, lang])
    stages = 2 if prefix else 8
    expected = np.repeat(normal[None], stages, axis=0)
    if not prefix:
        expected[[2, 7]] *= -1
        expected[4, group == 4] *= -1
    score_error = _error(raw, _field(prefix, "score"), expected, 1e-10)
    delta = np.zeros((stages, 64, 2))
    projection = np.zeros_like(delta)
    length = _length(state)
    before = state.astype(np.float32)
    direction = length * axis[group, None, :] * np.array([0.02, -0.02])[None, :, None]
    for stage in range(1, stages):
        strength = expected[stage, :, 2 if stage >= 6 else 0]
        # The hook subtracts rounded residuals in FP32, then takes FP64 norms.
        after = (state + direction * strength[:, None, None]).astype(np.float32)
        relative = (after - before).astype(float) / length
        delta[stage] = np.linalg.norm(relative, axis=-1)
        projection[stage] = np.einsum("ijd,id->ij", relative, axis[group])
    name = _field(prefix, "delta")
    delta_error = _error(raw, name, delta, 2e-6)
    if (raw[name] < 0).any() or raw[name][0].any():
        raise ValueError("Negative step or nonzero blank write")
    signed = _field(prefix, "projection")
    projection_error = _error(raw, signed, projection, 2e-6)
    if raw[signed][0].any() or (np.abs(raw[signed]) > raw[name] + 1e-10).any():
        raise ValueError("Impossible signed write projection")
    return score_error, delta_error, projection_error


def physical(data, raw):
    """Return axis error, then calibration/test errors for scores, norms and projections."""
    _panels(data)
    stored = raw.get("axis")
    if not isinstance(stored, np.ndarray) or stored.ndim != 2 or not stored.shape[1]:
        raise ValueError("Missing write width")
    state, keys = _capture(raw, "history", stored.shape[1])
    means = keys.reshape(8, 2, 2, 2, 3, -1).mean(3)
    signed = _unit(state).reshape(8, 2, 2, 2, 2, -1)
    # Contrast the displays showing the recorded response first and last.
    contrast = signed[..., 0, :] - signed[..., 1, :]
    by_group = (contrast[:, :, 0] - contrast[:, :, 1]).sum((1, 2))
    axis = _unit(np.stack([by_group[np.arange(8) != g].sum(0) for g in range(8)]))
    axis_error = _error(raw, "axis", axis, 1e-10)
    cs, cd, cp = _panel_errors(data, raw, "calibration", axis, means)
    ts, td, tp = _panel_errors(data, raw, "", axis, means)
    return np.array([axis_error, cs, ts, cd, td, cp, tp], dtype=np.float64)
