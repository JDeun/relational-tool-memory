"""R7378. Identify the program behind each of two distinct forward probes."""

from random import Random

import numpy as np
from rtm_repair_forward_tools import execute
from rtm_repair_ruleprobe_programs import pack, predict
from rtm_repair_ruleprobe_tools import _draw

SEED = 7378039
_STATES = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], dtype=np.int8)


def _plan(anchors, past_inputs, probes, requested, *, seed=SEED):
    """Select all additional inputs before either tool is called."""
    used = (
        set(anchors[..., 0].flat) | set(past_inputs) | set(probes.flat) | set(requested)
    )
    rng = Random(seed)
    rules, inputs = [], []
    for anchor in anchors:
        compatible = np.logical_and.reduce([predict(x) == pack(y) for x, y in anchor])
        pair = np.flatnonzero(compatible)
        if len(pair) != 2:
            raise ValueError("Expected exactly two rules consistent with the anchors")
        rules.append(pair)
        while True:
            text = _draw(rng, (False, False))
            if text not in used:
                a, b = predict(text)[pair]
                if a != b:
                    inputs.append(text)
                    used.add(text)
                    break
    return rules, np.asarray(inputs, dtype=str)


def _programs(pair, text, replies):
    """Map each visible output to its program, irrespective of world ordering."""
    predicted = predict(text)[pair]
    observed = np.array([pack(y) for y in replies])
    matches = observed[:, None] == predicted[None, :]
    if not ((matches.sum(0) == 1).all() and (matches.sum(1) == 1).all()):
        raise ValueError("Responses do not distinguish the two candidate rules")
    return matches.argmax(1)


def _orientations(pair, history, receipt):
    """Find the state that marks each rule's two archived outputs positive."""
    required = np.empty((2, 2), dtype=np.int8)
    for i in (0, 1):
        first, other = history[i::2]
        if first[0] != other[0] or receipt[i] != -receipt[i + 2]:
            raise ValueError("Mismatched past alternatives")
        ids = _programs(pair, first[0], (first[1], other[1]))
        required[ids, i] = receipt[i::2]
    supported = (_STATES[:, None, :] == required[None, :, :]).all(2)
    return supported.argmax(0), ~supported.any(1)


def second(d):
    """Generate and run one extra distinct input per possible inspection slot."""
    anchors = np.asarray(d["anchor"])
    history = np.asarray(d["historyExample"])
    probes = np.asarray(d["probes"])
    # The only request field available to the planner is the input text.
    requested = d["ticket"][:, 0]
    if (
        anchors.shape != (16, 2, 2)
        or history.shape != (64, 2)
        or probes.shape != (16, 4)
        or np.shape(requested) != (128,)
    ):
        raise ValueError("Invalid forward inputs")
    pairs, inputs = _plan(anchors, history[:, 0], probes, requested)
    receipt = np.asarray(d["receipt"])
    chosen = np.asarray(d["chosen"])
    observed = np.asarray(d["observed"])
    if (
        receipt.shape != (64,)
        or not np.isin(receipt, (-1, 1)).all()
        or chosen.shape != (16, 3)
        or chosen.dtype.kind not in "iu"
        or not np.isin(chosen[:, 2], range(4)).all()
        or observed.shape != (16, 3, 2)
    ):
        raise ValueError("Invalid past signs or active probe layout")

    replies = np.asarray(
        [
            [execute(s // 2, world, text) for world in (0, 1)]
            for s, text in enumerate(inputs)
        ],
        dtype=str,
    )
    agree = np.empty((16, 2, 2), dtype=bool)
    aligned = np.empty((16, 2), dtype=np.int8)
    split = np.empty((16, 4), dtype=bool)
    for s, pair in enumerate(pairs):
        first_ids = _programs(pair, probes[s, chosen[s, 2]], observed[s, 2])
        next_ids = _programs(pair, inputs[s], replies[s])
        agree[s] = first_ids[:, None] == next_ids[None, :]
        block = slice(4 * s, 4 * s + 4)
        states, split[s] = _orientations(pair, history[block], receipt[block])
        aligned[s] = states[first_ids]
    return {
        "second": inputs,
        "response": replies,
        "agree": agree,
        "aligned": aligned,
        "split": split,
    }
