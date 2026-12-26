"""R6257. Freeze all pre-intervention actions using only masked inputs."""

import json

import numpy as np
import rtm_repair_notice_data as data
import rtm_repair_notice_reference as check
from rtm_prefix_locks import PINS

io = data.io
NAMES = ("qwen", "gemma")
ARMS = (
    "joint",
    "episode",
    "relation",
    "off",
    "lexical",
    "semantic",
    "direct",
    "linear",
    "outside",
)
WEIGHT = np.array([0.65, 0.35])
DEST = data.file(6257, "policy")


def margin(y):
    choice = y[..., 0] - y[..., 1]
    return (choice[..., 0] - choice[..., 1]) / 2


def methods(a, z):
    sim, sign, words = check.features(a, z["capture_mlpInput"][:144].reshape(72, 2, -1))
    np.testing.assert_allclose(sim, z["similarity"], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(sign, z["signs"])
    np.testing.assert_array_equal(sign[:, np.arange(4) ^ 2], z["damagedSigns"])
    raw = margin(z["capture_logits"][:96].reshape(48, 2, 2))
    scaled = raw / np.sqrt((raw[a["family"] < 3] ** 2).mean())
    np.testing.assert_allclose(z["features"][:, :, :2], sim[:, None] * sign, atol=1e-6)
    np.testing.assert_allclose(
        z["features"][:, :, 2:4], scaled[:, None, None] * sign, atol=1e-6
    )
    lexical = words[:, None] * sign @ WEIGHT
    semantic = sim[:, None] * sign @ WEIGHT
    direct = raw[:, None] * (sign @ WEIGHT)
    fixed = np.broadcast_to(np.stack([lexical, semantic, direct]), (2, 3, 48, 4))
    scores = np.concatenate([margin(z["logits"]), fixed, z["external"]], 1)
    if scores.shape != (2, len(ARMS), 48, 4) or not np.isfinite(scores).all():
        raise ValueError("Unexpected action scores")
    # If the irrelevant channel is rewired, a single-channel score cannot change.
    for j, flip in ((1, 1), (2, 2), (3, 3)):
        np.testing.assert_allclose(
            scores[:, j], scores[:, j][:, :, np.arange(4) ^ flip], rtol=0, atol=0.001
        )
    return scores


def report():
    a = io.load(data.DEST, PINS[6254])
    rows = []
    for j, name in enumerate(NAMES, 6255):
        path = data.file(j, name)
        z = io.load(path, PINS[j])
        meta = json.loads(path.read_text())
        if (
            meta["registration"] != data.REG
            or meta["source"] != PINS[6254]
            or meta["name"] != name
            or meta["run"] != j
        ):
            raise ValueError("Incorrect checkpoint metadata")
        if [v["seed"] for v in meta["details"]] != [625402, 625403]:
            raise ValueError("Seed mismatch")
        for v in meta["details"]:
            if (
                v["live"][0] != 24
                or v["live"][1] > 0.001
                or v["offGap"] > 0.001
                or v["normRatio"] > 0.20001
            ):
                raise ValueError("Model integrity check failed")
        if (
            z["general_flipCount"][:, 1].any()
            or z["general_maxLogit"][:, 1].max() > 0.001
        ):
            raise ValueError("No-write interference")
        rows.append(methods(a, z))
    scores = np.stack(rows)
    return {
        "run": 6257,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6254, 6255, 6256)],
        "models": NAMES,
        "arms": ARMS,
        "layout": "Model, seed, policy, notice and linkage. A negative score inspects operation one. Lexical, semantic and direct combine word overlap, projected similarity or frozen margin with observed mappings.",
    }, {"scores": scores, "choice": (scores < 0).astype(np.int8)}


if __name__ == "__main__":
    io.save(DEST, *report())
