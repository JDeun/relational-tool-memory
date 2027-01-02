"""Outcome-free replay of two archived SQL histories on the four CPU readers."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_defer as select
import rtm_repair_memodaydory_modulate as mod
from rtm_repair_memodaydory_compactscore import archives

HISTORY = (
    (
        "rtm-dory2-cpu-modulation-010b434ff",
        "1d8903cd6ca44e6c5fa652e9357cd35ceafb3f8846a7bfcc177bd07bd860bb83",
        "c15a6dfb0b6c9445684218a6730d99e428149921b0b71b395bbbac4798325418",
    ),
    (
        "rtm-dory2-cpu-defer-9fe465127",
        "0393f1cc09f9a5fcdde985a00f37b399721f85b0f34ea5fdba7246f19c29b6d2",
        "c7c904f618ca11f6979c20ebd9c7de723461bb9acd80bbf9cb4650f006be4d16",
    ),
)


def compare(old, new):
    """Count changed sites, conserving the fixed phase order and four tested arms."""
    if (
        old.shape != new.shape
        or old.ndim != 8
        or old.dtype != bool
        or new.dtype != bool
        or old.shape[1] != 7
        or old.shape[-5:] != (3, 2, 4, 2, 32)
    ):
        raise ValueError(
            "Expected matched rule/arm/history/copy/twin/phase/direction/site arrays"
        )
    # The last three control arms are never modified or counted as remeasured.
    np.testing.assert_array_equal(new[:, 4:], old[:, 4:])
    for x in (old, new):
        np.testing.assert_array_equal(x[..., :2, :, :], x[..., 2:, :, :])
    different = old[:, :4] != new[:, :4]
    counts = different.sum((2, 3, 4, 5, 6, 7))
    affected = different.any((3, 4, 5, 6, 7)).sum(2)
    return {"changes": counts.tolist(), "affectedHistories": affected.tolist()}


def replay(raw, prior, folder, history, program):
    name, digest, seal = history
    root = folder.parent / name
    path = root / "measure.json"
    info = json.loads(path.read_text())
    if io.sha(path) != digest or io.sha(path.with_suffix(".npz")) != info["raw"]:
        raise ValueError("Wrong SQL observations")
    with np.load(path.with_suffix(".npz")) as data:
        old = data["old"]
        prob = data["prob"][..., 0, :]
        for field in ("site", "copy", "reply", "prob"):
            observation = data[field][..., 0, :]
            np.testing.assert_array_equal(
                observation[..., :2, :], observation[..., 2:, :]
            )
    stored = io.load(root / "seal.json", seal)
    record = json.loads((root / "seal.json").read_text())
    if record["sources"] != [digest, select.PAIR] or record["rules"] != list(
        program.RULES
    ):
        raise ValueError("Unexpected history or rule list")
    baseline = program.project(prior["scores"], old, prob)
    for k in stored:
        np.testing.assert_array_equal(stored[k], baseline[k], strict=True)
    result = {
        "rules": program.RULES,
        "source": [digest, seal],
        "historyPairs": len(old),
    }
    for tag, scores in zip(("standard", "compact"), raw["scores"], strict=True):
        inputs = prior["scores"].copy()
        inputs[:4] = scores
        current = program.project(inputs, old, prob)
        np.testing.assert_array_equal(current["index"], stored["index"])
        if program is mod:
            result[tag] = {"answer": compare(stored["pred"], current["pred"])}
        else:
            result[tag] = {
                "answer": compare(stored["pred"][None], current["pred"][None]),
                "membership": compare(stored["keep"], current["keep"]),
            }
    return result


def report(folder, digest, prior):
    raw, src = archives(folder, digest, prior, select.PAIR)
    return {
        "sources": [digest, select.PAIR],
        "arms": select.ARMS[:4],
        "layout": "Differences from archived decisions by rule and measured arm. Selective answers are fixed across rules. Counts include all phases, both twins and both orientations. No targets or fresh model calls.",
        "modulation": replay(raw, src, folder, HISTORY[0], mod),
        "selection": replay(raw, src, folder, HISTORY[1], select),
        "restored": True,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])),
            sort_keys=True,
            allow_nan=False,
        )
    )
