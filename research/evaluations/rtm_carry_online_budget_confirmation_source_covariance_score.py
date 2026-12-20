"""R5761. Rebuild frozen reads and compare time-ordered forecasts after publication."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_metrics as metrics
import rtm_carry_online_budget_confirmation_source_covariance_verify as audit

pack = audit.pack
cv = pack.cv
score = cv.score
DEST = score.path(5761, "class_score")
COMMIT = "845a36c6baf7b6ec6c80be07f15ee509313217d6"
FORECASTS = (
    "6726548dfef36520e35ebf603a1785b06a3b6a62d9fada91229f867cf8af365f",
    "683210bf6e5c22f904db64e156c5b861aa6c53625d1f28c5845a9b33cf8b09c3",
)
CONTROL = "6bc7c470a7fef6e8e1c45f2c52bd9224048481b7fb70c6d09d7b16a483c33d60"
KEYS = (
    "run",
    "registration",
    "forecastCommit",
    "inputs",
    "control",
    "forecasts",
    "arms",
    "required",
    "names",
    "seeds",
    "fields",
    "flows",
    "fee",
    "margin",
)


def report():
    score.source.prev.verify(cv.DEST, CONTROL)
    if audit.live.ARMS != metrics.LIVE:
        raise ValueError("Arm order changed")
    models = {}
    logits = []
    for i, name in enumerate(score.BONES):
        path = score.path(5759 + i, "class-" + name)
        score.source.prev.verify(path, FORECASTS[i])
        meta, errors, part = audit.verify(path, name)
        models[name] = {
            "checked": errors,
            "ordinary": meta["live"]["ordinary"],
            "blockRows": meta["live"]["hiddenBlockRows"],
            "seconds": meta["seconds"],
        }
        logits.append(part)
    values = np.stack(logits, axis=1)
    doc = {
        "run": 5761,
        "registration": pack.REG,
        "forecastCommit": COMMIT,
        "inputs": audit.live.LOCK,
        "forecasts": FORECASTS,
        "control": CONTROL,
        "arms": metrics.ARMS,
        "required": metrics.REQUIRED,
        "names": score.BONES,
        "seeds": audit.live.SEEDS,
        "fields": metrics.FIELDS,
        "flows": cv.replay.FLOWS,
        "fee": score.loss.FEE,
        "margin": score.MARGIN,
        "models": models,
        "axes": {
            "values": "row model seed arm field",
            "difference": "cost of arms[1:] minus hidden",
            "passes": "model seed",
        },
    }
    raw = {}
    start = 0
    with (
        np.load(audit.pack.DEST.with_suffix(".npz")) as inputs,
        np.load(cv.DEST.with_suffix(".npz")) as reference,
    ):
        for name, sources in zip(
            cv.replay.FLOWS, (cv.replay.SOURCES[:2], cv.replay.SOURCES[2:]), strict=True
        ):
            v = cv.replay.load_flow(sources)
            n = len(v["y"])
            np.testing.assert_array_equal(v["ids"], reference[name + "_ids"])
            v["base"] = reference[name + "_base"]
            np.testing.assert_array_equal(
                v["base"], inputs["base"][572 + start : 572 + start + n]
            )
            direct = reference[name + "_forecasts"][..., cv.ARMS.index("raw"), :]
            np.testing.assert_array_equal(
                direct, np.broadcast_to(direct[:, :1, :1], direct.shape)
            )
            doc[name], data = metrics.evaluate(
                v, values[start : start + n], direct[:, 0, 0]
            )
            raw.update({name + "_" + k: x for k, x in data.items()})
            start += n
    if len(values) != start:
        raise ValueError("Unscored predictions")
    doc["passed"] = all(doc[name]["passed"] for name in cv.replay.FLOWS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
