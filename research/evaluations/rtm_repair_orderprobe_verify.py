"""R6661. Independently reconstruct order probes and gated path rewards."""

import re
import unicodedata

import numpy as np
import rtm_repair_orderprobe_data as data
import rtm_repair_span_verify as previous

io = data.io
PINS = data.PINS
DEST = data.file(6661, "verify")
SOURCES = (6402, 6441, 6590, 6596, 6598, 6619, 6633, 6647, 6655, 6656, 6657, 6658, 6660)


def instructions(packet, prefix):
    """Return shuffled row per canonical instruction and the held ticket mapping."""
    text = data.canonical()
    normalized = {
        " ".join(unicodedata.normalize("NFKC", s).casefold().split()) for s in text
    }
    questions, prompts = packet["question"], packet["prompt"]
    if (
        text.shape != (68,)
        or len(normalized) != 68
        or questions.shape != (68,)
        or set(questions) != set(text)
        or prompts.shape != (68, 2)
        or len(set(prompts.flat)) != 136
        or prefix.shape != (240,)
    ):
        raise ValueError("Invalid or repeated instruction")
    language = np.array([int(bool(re.search("[가-힣]", s))) for s in text])
    np.testing.assert_array_equal(
        language, np.repeat([0, 1, 0, 1, 0, 1], [6, 6, 12, 12, 16, 16])
    )
    index = {question: i for i, question in enumerate(questions)}
    rows = np.array([index[q] for q in text])
    for i, question in enumerate(text):
        ask, action, literal = data.ASK[language[i]]
        for view, (a, b) in enumerate(((action, literal), (literal, action))):
            expected = [ask, question, f"A. {a}", f"B. {b}", "Answer:"]
            if prompts[rows[i], view].split("\n") != expected:
                raise ValueError("Display order or question mismatch")

    lookup = {question: i for i, question in enumerate(text)}
    for start, begin, end in ((0, 0, 12), (120, 12, 36)):
        blocks = [s.rstrip("\n").rsplit("\n", 1) for s in prefix[start : start + 96]]
        if any(len(block) != 2 or block[1] not in lookup for block in blocks):
            raise ValueError("Missing question line")
        bodies, lines = zip(*blocks, strict=True)
        if bodies[:48] != bodies[48:] or len(set(bodies)) != 48:
            raise ValueError("Unpaired ticket bodies")
        mapping = np.array([lookup[s] for s in lines])
        np.testing.assert_array_equal(
            np.sort(mapping), np.repeat(np.arange(begin, end), 96 // (end - begin))
        )
        np.testing.assert_array_equal(mapping[48:], mapping[:48] + 1)
        np.testing.assert_array_equal(mapping[:48] % 2, 0)
    return rows, language, mapping


def difference(actual, saved):
    if actual.shape != saved.shape or not np.isfinite(saved).all():
        raise ValueError("Missing or nonfinite result")
    np.testing.assert_allclose(actual, saved, atol=1e-12, rtol=0)
    return np.abs(actual - saved)


def check_gate(packet, prefix, logits, branch, gate):
    rows, language, mapping = instructions(packet, prefix)
    if (
        logits.shape != (2, 68, 2, 2)
        or not np.isfinite(logits).all()
        or branch.shape != (2, 6, 2, 120)
        or not np.isfinite(branch).all()
        or gate["score"].shape != (2, 3, 68)
        or not np.isfinite(gate["score"]).all()
        or gate["mask"].shape != (2, 3, 96)
        or gate["mask"].dtype.kind != "b"
    ):
        raise ValueError("Unexpected order probe inputs")
    x = logits[:, rows].astype(np.float64)
    raw = ((x[:, :, 0, 0] - x[:, :, 0, 1]) + (x[:, :, 1, 1] - x[:, :, 1, 0])) / 2
    anchors = raw[:, :12].reshape(2, 2, 6).mean(-1)
    expected = np.stack([raw - anchors[:, language], raw], axis=1)
    errors = {
        "rawError": difference(raw, gate["raw"]),
        "scoreError": difference(expected, gate["score"][:, :2]),
    }
    if "center" in gate:
        errors["centerError"] = difference(anchors, gate["center"])
    if "task" in gate:
        np.testing.assert_array_equal(gate["task"], branch[:, 0, 1] > 0)
    # The trigram fit is outside this audit. Check its model invariance and
    # recombine it with the same independent ticket filter as both probe scores.
    np.testing.assert_array_equal(gate["score"][0, 2], gate["score"][1, 2])
    methods = np.concatenate([expected, gate["score"][:, 2:]], axis=1)
    mask = (branch[:, 0, 1, None, :96] > 0) & (methods[:, :, mapping] > 0)
    np.testing.assert_array_equal(mask, gate["mask"])
    return mask, {**errors, "rows": rows, "mapping": mapping}


def report():
    def load(n, label):
        path = io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
        return io.load(path, PINS[n])

    prompts = load(6619, "span-data")
    logits = np.stack(
        [
            load(6656, "orderprobe-qwen")["logits"],
            load(6657, "orderprobe-gemma")["logits"],
        ]
    )
    mask, errors = check_gate(
        load(6655, "orderprobe-data"),
        prompts["prefix"],
        logits,
        load(6633, "span-paired")["raw"],
        load(6658, "orderprobe-gate"),
    )
    choice = load(6647, "guard-policy")["choice"]
    if (
        choice.shape != (2, 2, 2, 39, 4, 2, 16, 720)
        or choice.dtype != np.int8
        or np.any((choice < -1) | (choice > 1))
    ):
        raise ValueError("Invalid frozen choices")
    stream = load(6590, "replica-stream")
    topic = load(6596, "replica-score")["topic"]
    gold = load(6598, "replica-harm")["literalGold"]
    np.testing.assert_array_equal(np.sort(gold, axis=1), np.tile([0, 1], (48, 1)))
    # This replays the actual output table, counting literal ties as incorrect.
    conditions = [2, 4, 5, 6]
    paths = previous.replay(
        choice,
        mask,
        stream["ticket"][conditions],
        stream["clean"][conditions],
        topic,
        prompts["family"],
        gold[:, 0],
        load(6402, "focus-score")["point"],
        load(6441, "source-mass")["cases"],
    )
    saved = load(6660, "orderprobe-replay")
    for key, values in zip(("path", "literal", "loss"), paths, strict=True):
        errors[key + "Error"] = difference(values, saved[key])
    return {
        "run": 6661,
        "registration": data.REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Shuffled rows and held question indices in canonical order. Raw and centered/unadjusted score errors. Trigram scores reused. Absolute action, literal and lost-credit errors by model, seed, method, reader, condition, population and path.",
    }, errors


if __name__ == "__main__":
    io.save(DEST, *report())
