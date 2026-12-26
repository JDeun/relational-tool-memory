"""R8851. Re-test the frozen stopping rule and follow its effect through two readers."""

import numpy as np
import rtm_repair_memodayplatform_data as platform
import rtm_repair_memodaypush_data as room
import rtm_repair_memodayrepeatflip_data as data
from rtm_repair_memodaycadence_score import SEED, changes, score
from rtm_repair_memodayonestate_policy import _choose


def reader(future, raw, contrast, source, choice):
    if source.shape != (64, 128, 8) or choice.shape != (4, 64, 128, 8):
        raise ValueError("Expected one severe panel with four strategies")
    x = raw["scores"].astype(np.float64)
    diff = x[:, 3] - x[:, 4]
    explicit = _choose(np.stack([diff, -diff], 1), np.sort(future, -1)[:, None])
    pos = (np.arange(128)[:, None] * 8 + np.arange(8)) % 64
    offers = future.transpose(0, 2, 1)
    target = offers[pos, source]
    blank = np.repeat(future.min(-1)[:, None], 2, axis=1)
    return np.stack(
        [
            (r[pos, choice] == target).sum((2, 3, 4))
            for r in (contrast, explicit, blank, offers)
        ]
    )


def assess(hits):
    if hits.shape != (2, 2, 4, 4, 64) or np.any((hits < 0) | (hits > 4096)):
        raise ValueError("Invalid reader outcome counts")
    controls = np.stack(
        [hits[:, :, 0, 0], hits[:, :, 3, 3], hits[:, :, 1, 3], hits[:, :, 2, 3]], axis=2
    )
    diffs = (hits[:, :, 0, 3:4].astype(np.int64) - controls) / 4096
    delta = diffs.mean(-1)
    draws = np.random.default_rng(SEED).integers(64, size=(4096, 64))
    ci = np.moveaxis(
        np.quantile(diffs[..., draws].mean(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    gate = (delta >= np.array([0.005, 0.01, 0.01, 0.01])) & (ci[..., 0] > 0)
    return {
        "readerHits": hits,
        "readerDelta": delta,
        "readerCI": ci,
        "transfer": gate[:, :, 0],
        "unique": gate[:, :, 1:].all(-1),
    }


def report():
    lock, truth = data.read(8849), data.read(8850)
    candidate = score(lock, truth, SEED)
    control = score({"choice": lock["continuousChoice"]}, truth, SEED)
    diff = changes(
        candidate["hits"], control["hits"], (lock["continuousSignal"], lock["signal"])
    )
    rows = []
    for study, n in ((room, 8813), (platform, 8826)):
        future = study.read(n)["future"]
        contrast = study.read(n + 4)["contrast"]
        rows.append(
            [
                reader(
                    future,
                    study.read(n + 2 + m),
                    contrast[m],
                    truth["source"],
                    lock["choice"][0],
                )
                for m in range(2)
            ]
        )
    result = assess(np.array(rows))
    return {
        "run": 8851,
        "registration": data.REG,
        "sources": [
            data.PINS[n]
            for n in (8813, 8815, 8816, 8817, 8826, 8828, 8829, 8830, 8849, 8850)
        ],
        "seed": SEED,
        "layout": "R8846 criteria unchanged. Reader hits per room/platform, Qwen/Gemma, internal/explicit/off/direct, 4 strategies, 64 severe streams. Reader differences use internal signal minus internal ignore then direct, explicit and off signal, conditional on the fixed prompts.",
    }, {
        **candidate,
        **diff,
        "continuousHits": control["hits"],
        "continuousEarly": control["early"],
        **result,
    }


if __name__ == "__main__":
    data.io.save(data.file(8851, "score"), *report())
