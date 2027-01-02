"""R7086. Replay assignments, support states and signed writes on unique inputs."""

import numpy as np
import rtm_repair_axisprobe_check as prior
import rtm_repair_iodelta_check as old
from rtm_repair_casewrite_queries import DESCRIPTIONS
from rtm_repair_casewrite_tools import _run, library
from rtm_repair_iodelta_data import panel
from rtm_repair_iodelta_verify import character
from rtm_repair_unique_inputs import inputs
from rtm_repair_unique_text import GENERAL, TEMPLATES


def _panels(data):
    probes, observations = library()
    old._exact(data, "inputs", probes)
    old._exact(data, "outputs", observations)
    old._exact(data, "signal", np.tile([[0, 1, 1, 1], [0, -1, -1, -1]], (8, 1, 1)))
    old._exact(data, "general", GENERAL)
    past = (
        old._unique(probes)
        | old._unique(np.asarray([old.IO_EN, old.IO_KO])[..., 0])
        | old._unique(prior.previous.INPUTS)
        | old._unique(prior.holdout.INPUTS)
    )
    for prefix, values, templates, seed in (
        ("history", prior.bank.SUPPORT, prior.bank.SUPPORT_TEXT, None),
        ("calibration", prior.bank.CALIBRATION, prior.bank.CALIBRATION_TEXT, 706621),
    ):
        index, prompts, examples = panel(values, templates, seed)
        old._exact(data, prefix + "Index", index)
        old._exact(data, prefix, prompts)
        old._exact(data, prefix + "Example", examples)
        past.update(old._unique(values))
    old._exact(data, "receipt", 1 - 2 * data["historyIndex"][:, 2])
    bank = inputs()
    distinct = old._unique(bank)
    if bank.shape != (8, 32) or len(distinct) != 256 or past & distinct:
        raise ValueError("Missing or reused input")

    # Replay the three independent streams, including per-block balance.
    label_rng = np.random.default_rng(708101)
    rows = np.array(list(np.ndindex(2, 2, 2)))
    groups = np.tile(np.repeat(np.arange(8), 8), 4)
    lang, side, _ = np.concatenate([label_rng.permutation(rows) for _ in range(32)]).T
    value_rng = np.random.default_rng(708102)
    x = (
        np.array([value_rng.permutation(row) for row in bank])
        .reshape(8, 4, 8)
        .transpose(1, 0, 2)
        .ravel()
    )
    template_rng = np.random.default_rng(708103)
    template = np.empty(256, dtype=int)
    for g, l in np.ndindex(8, 2):
        template[(groups == g) & (lang == l)] = template_rng.permutation(
            np.tile(np.arange(8), 2)
        )
    ix = np.column_stack((groups, lang, side, template))
    old._exact(data, "index", ix)
    if data["index"].dtype.kind not in "iu":
        raise ValueError("Expected integral assignment")
    examples, prompts = [], []
    for value, (g, l, s, v) in zip(x, ix, strict=True):
        output = _run(g, s, value)
        if output == _run(g, 1 - s, value):
            raise ValueError("Input cannot distinguish both operations")
        examples.append((value, output))
        request = TEMPLATES[l][v].format(
            x=old._visible(g, value), y=old._visible(g, output)
        )
        tail = (
            f"Request: {request}\nWhich operation was requested?\nAnswer:",
            f"요청: {request}\n어떤 작업을 요청했나요?\n답:",
        )[l]
        a, b = DESCRIPTIONS[g]
        prompts.append((f"A. {a}\nB. {b}\n{tail}", f"A. {b}\nB. {a}\n{tail}"))
    old._exact(data, "example", examples)
    old._exact(data, "prompt", prompts)


def _centers(history):
    """Swap the two role centers independently within each variant."""
    pairs = history.reshape(8, 2, 2, 2, *history.shape[1:])
    a, b = pairs[:, :, :, 0], pairs[:, :, :, 1]
    for left, right in (
        (a, b),
        (a[:, :, ::-1], b[:, :, ::-1]),
        (a[:, :, ::-1], b),
        (a, b[:, :, ::-1]),
    ):
        yield (left + right) / 2


def _characters(data):
    def features(name):
        return np.stack(
            [
                character(*text.splitlines()[2].split("`")[1::2])
                for text in data[name][:, 0]
            ]
        )

    group, lang = data["index"][:, :2].T
    query = features("prompt")
    h = np.zeros((4, 256))
    for j, centers in enumerate(_centers(features("history"))):
        a, b = centers[group, lang].transpose(1, 0, 2)
        diff = a - b
        denom = (diff * diff).sum(-1)
        value = ((2 * query - a - b) * diff).sum(-1)
        np.divide(value, denom, out=h[j], where=denom > 4e-24)
    return np.clip(h, -1, 1)


def _query(raw, width):
    tokens = raw.get("tokens")
    if (
        not isinstance(tokens, np.ndarray)
        or tokens.shape != (256, 2)
        or tokens.dtype.kind not in "iu"
        or (tokens <= 0).any()
        or (tokens[:, 0] != tokens[:, 1]).any()
    ):
        raise ValueError("Missing or unpaired query tokens")
    parts = old._array(raw, "parts", (256, 3, width), np.float32)
    x, y, body = old._unit(parts).transpose(1, 0, 2)
    return np.stack((old._unit(y - x), y, body), axis=1)


def individual(data, raw):
    """Return clean per-input relation scores in support variant order."""
    width = prior._width(raw)
    _, history = old._capture(raw, "history", width)
    group, lang = data["index"][:, :2].T
    pairs = history[:, 0].reshape(8, 2, 2, 2, width)[group, lang]
    return old._scores(_query(raw, width)[:, None, 0], pairs)


def _writes(raw, axis, strength):
    state = old._array(raw, "state", (256, 2, axis.size), np.float32)
    length = old._length(state)
    before = state.astype(np.float32)
    signed = np.zeros((11, 256, 2))
    norms = np.zeros_like(signed)
    for stage in range(1, 11):
        step = strength[stage, :, None] * np.array([0.02, -0.02])
        moved = (state + length * step[..., None] * axis).astype(np.float32)
        change = (moved - before).astype(float) / length
        norms[stage] = np.linalg.norm(change, axis=-1)
        signed[stage] = change @ axis
    de = old._error(raw, "delta", norms, 2e-6)
    pe = old._error(raw, "projection", signed, 2e-6)
    if (
        raw["delta"][0].any()
        or raw["projection"][0].any()
        or (raw["delta"] < 0).any()
        or (abs(raw["projection"]) > raw["delta"] + 1e-10).any()
    ):
        raise ValueError("Impossible projection or nonzero blank write")
    return de, pe


def _ordinary(raw):
    for key in ("ordinaryFirst", "ordinaryLast", "ordinaryError"):
        row = raw.get(key)
        if (
            not isinstance(row, np.ndarray)
            or row.shape != (24,)
            or not np.isfinite(row).all()
            or (row < 0).any()
        ):
            raise ValueError("Invalid bypass capture")
        if key != "ordinaryError" and row.dtype.kind not in "iu":
            raise ValueError("Expected integer token IDs")
    # The paired outcome verifier records genuine restoration failures.
    return raw["ordinaryError"].max()


def physical(data, raw, beta):
    """Max errors for axis, literal scores, state scores, norm, projection and bypass."""
    _panels(data)
    if beta.shape != (8, 3, 7) or not np.isfinite(beta).all():
        raise ValueError("Invalid calibration coefficients")
    width = prior._width(raw)
    head = old._array(raw, "head", (2, width), np.float32)
    gain = old._array(raw, "gain", (width,), np.float32)
    axis = old._unit((head[0] - head[1]) * gain)
    ae = old._error(raw, "axis", np.tile(axis, (8, 1)), 1e-10)
    h = _characters(data)
    he = old._error(data, "character", h, 1e-10)
    saved, history = old._capture(raw, "history", width)
    old._length(saved)
    group, lang = data["index"][:, :2].T
    query = _query(raw, width)
    scores = np.stack([old._scores(query, c[group, lang]) for c in _centers(history)])
    order = np.array([0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 0])
    expected = scores[order]
    expected[9, group == 2] = scores[1, group == 2]
    se = old._error(raw, "score", expected, 1e-10)
    features = np.concatenate((scores, h[..., None]), axis=-1)
    z = (features * beta[group, 1, 1:5]).sum(-1)
    combined = np.tanh(z / 2)
    strength = combined[order]
    strength[0] = 0
    strength[1:5] = scores[:, :, 0]
    strength[9, group == 2] = combined[1, group == 2]
    de, pe = _writes(raw, axis, strength)
    return np.array([ae, he, se, de, pe, _ordinary(raw)], dtype=float)
