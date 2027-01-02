"""R7077. Reconstruct displays, endpoint scores and both write directions."""

import numpy as np
import rtm_repair_axisprobe_holdout as holdout
import rtm_repair_iodelta_bank as bank
import rtm_repair_iodelta_check as old
import rtm_repair_iodelta_holdout as previous
from rtm_repair_casewrite_queries import DESCRIPTIONS
from rtm_repair_casewrite_tools import _run, library


def _panels(data):
    inputs, outputs = library()
    old._exact(data, "inputs", inputs)
    old._exact(data, "outputs", outputs)
    old._exact(data, "signal", np.tile([[0, 1, 1, 1], [0, -1, -1, -1]], (8, 1, 1)))
    seen = old._unique(inputs) | old._unique(np.asarray([old.IO_EN, old.IO_KO])[..., 0])
    seen.update(old._unique(previous.INPUTS))
    wording = set(np.asarray(previous.TEMPLATES).flat)
    canonical = np.array(list(np.ndindex(8, 2, 2, 2)))
    old._exact(data, "receipt", 1 - 2 * canonical[:, 2])
    for prefix, values, templates, seed in (
        ("history", bank.SUPPORT, bank.SUPPORT_TEXT, None),
        ("calibration", bank.CALIBRATION, bank.CALIBRATION_TEXT, 706621),
        ("", holdout.INPUTS, holdout.TEMPLATES, 707223),
    ):
        unique, texts = old._unique(values), set(np.asarray(templates).flat)
        if len(unique) != 32 or seen & unique or len(texts) != 4 or wording & texts:
            raise ValueError("Repeated input or template")
        seen.update(unique)
        wording.update(texts)
        prompts, examples = [], []
        for g, lang, side, v in canonical:
            x = values[g][lang][v]
            y = _run(g, side, x)
            if y == _run(g, 1 - side, x):
                raise ValueError("Ambiguous operation")
            examples.append((x, y))
            request = templates[lang][v].format(
                x=old._visible(g, x), y=old._visible(g, y)
            )
            tail = (
                f"Request: {request}\nWhich operation was requested?\nAnswer:",
                f"요청: {request}\n어떤 작업을 요청했나요?\n답:",
            )[lang]
            a, b = DESCRIPTIONS[g]
            prompts.append((f"A. {a}\nB. {b}\n{tail}", f"A. {b}\nB. {a}\n{tail}"))
        order = (
            np.arange(64)
            if seed is None
            else np.random.default_rng(seed).permutation(64)
        )
        name = old._field(prefix, "index")
        old._exact(data, name, canonical[order])
        if data[name].dtype.kind not in "iu":
            raise ValueError("Expected integral index")
        old._exact(data, old._field(prefix, "example"), np.asarray(examples)[order])
        old._exact(data, prefix or "prompt", np.asarray(prompts)[order])


def _width(raw):
    item = raw.get("historyParts")
    if not isinstance(item, np.ndarray) or item.ndim != 3 or not item.shape[-1]:
        raise ValueError("Missing memory width")
    return item.shape[-1]


def individual(data, raw):
    """Use each clean support input independently, with both response centers."""
    width = _width(raw)
    _, history = old._capture(raw, "history", width)
    _, query = old._capture(raw, "", width)
    group, lang = data["index"][:, :2].T
    pairs = history[:, 0].reshape(8, 2, 2, 2, width)[group, lang]
    return old._scores(query[:, None, 0], pairs)


def _stages(history, query, group, lang):
    # Each support variant has both sides. A switch trades its two centers
    # before averaging variants, including for the output and whole-body keys.
    first, second = history.reshape(8, 2, 2, 2, 3, -1).transpose(3, 0, 1, 2, 4, 5)
    clean = old._scores(query, ((first + second) / 2)[group, lang])
    scores = np.repeat(clean[None], 13, axis=0)
    scores[[2, 7]] *= -1
    scores[4, group == 4] *= -1
    for v, switched in enumerate(
        (first[:, :, ::-1] + second, first + second[:, :, ::-1])
    ):
        scores[[8 + v, 11 + v]] = old._scores(query, (switched / 2)[group, lang])
    return scores


def _writes(raw, prefix, group, state, scores, axis, legacy):
    delta = np.zeros((*scores.shape[:2], 2))
    projection = np.zeros_like(delta)
    fixed = np.zeros_like(delta)
    length = old._length(state)
    before = state.astype(np.float32)
    for stage in range(1, len(scores)):
        basis = (legacy if stage in (6, 7, 11, 12) else axis)[group]
        step = scores[stage, :, 0, None] * np.array([0.02, -0.02])
        moved = (state + length * step[..., None] * basis[:, None, :]).astype(
            np.float32
        )
        relative = (moved - before).astype(float) / length
        delta[stage] = np.linalg.norm(relative, axis=-1)
        projection[stage] = np.einsum("ijd,id->ij", relative, basis)
        # A projection onto a wrongly selected write axis could agree with
        # its intended magnitude. Also compare against one fixed direction.
        fixed[stage] = relative @ axis[0]
    size, signed = old._field(prefix, "delta"), old._field(prefix, "projection")
    reference = "calibrationHeadProjection" if prefix else "headProjection"
    de = old._error(raw, size, delta, 2e-6)
    pe = max(
        old._error(raw, signed, projection, 2e-6),
        old._error(raw, reference, fixed, 2e-6),
    )
    if (
        raw[size][0].any()
        or raw[signed][0].any()
        or raw[reference][0].any()
        or (abs(raw[reference]) > raw[size] + 1e-10).any()
        or (raw[size] < 0).any()
        or (abs(raw[signed]) > raw[size] + 1e-10).any()
    ):
        raise ValueError("Impossible write or nonzero baseline")
    return de, pe


def physical(data, raw):
    """Check the two axes, then calibration/test scores, norms and projections."""
    _panels(data)
    width = _width(raw)
    head = old._array(raw, "head", (2, width), np.float32)
    gain = old._array(raw, "gain", (width,), np.float32)
    axis = np.tile(old._unit((head[0] - head[1]) * gain), (8, 1))
    ae = old._error(raw, "axis", axis, 1e-10)
    states, history = old._capture(raw, "history", width)
    group, _, side, _ = data["historyIndex"].T
    records = np.arange(64)
    displays = old._unit(states)
    direction = displays[records, side] - displays[records, 1 - side]
    legacy = old._unit(np.stack([direction[group != g].sum(0) for g in range(8)]))
    le = old._error(raw, "legacyAxis", legacy, 1e-10)
    group, lang = data["calibrationIndex"][:, :2].T
    state, query = old._capture(raw, "calibration", width)
    means = history.reshape(8, 2, 2, 2, 3, width).mean(3)
    scores = np.repeat(old._scores(query, means[group, lang])[None], 2, axis=0)
    cs = old._error(raw, "calibrationScore", scores, 1e-10)
    cd, cp = _writes(raw, "calibration", group, state, scores, axis, legacy)
    group, lang = data["index"][:, :2].T
    state, query = old._capture(raw, "", width)
    scores = _stages(history, query, group, lang)
    se = old._error(raw, "score", scores, 1e-10)
    de, pe = _writes(raw, "", group, state, scores, axis, legacy)
    return np.array([le, ae, cs, se, cd, de, cp, pe], dtype=float)
