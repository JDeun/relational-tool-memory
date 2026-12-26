"""R5650. Remove shared offsets from the evidence used to select old experience."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_centered as centered
import rtm_carry_online_budget_confirmation_source_switch as old

check, prev, source, trial = old.check, old.prev, old.source, old.old
REG = "7b6d97f86d42ddcf631ca9ff090622f7228ea7b3"
LOCK = "ac5cab5fc511273231765b3b6a56ac4d49d145ca1c2a18a09bfe2442b73461f9"
DEST = check.ROOT / "rtm-autoresearch-5650-confirmation-source-offset.json"
RAW = DEST.with_suffix(".npz")
KEYS = (
    "run",
    "registration",
    "arms",
    "families",
    "rates",
    "fields",
    "sizes",
    "policies",
    "fit",
    "gates",
)


def compute(draws, recent, pred, fitted):
    if (
        pred.shape != (3, 7, 2673)
        or recent.shape != (3, 2673)
        or fitted.shape != (3, 2)
    ):
        raise ValueError("Expected forecasts fixed across all environments")
    result = np.empty((3, 4, 4, 3, 64, 7, 5))
    for i, a, b in np.ndindex(3, 4, 4):
        result[i, a, b] = centered.estimate(draws[a, b], recent[i], pred[i], fitted[i])
    return result


def describe(est, panels, baseline, previous):
    index, scores = old.choose(panels, est[..., 3:])
    d, v = old.summarize(
        scores, index, baseline[:, :, :, source.RESET], baseline[:, :, :, source.IGNORE]
    )
    d["broadTransfer"] = bool(
        (v["both"][:, :, :, source.ARMS.index("broad"), 0].sum(2)[:, -1] >= 60).all()
    )
    delta = previous[..., :2] - v["mean"][..., :2]
    d["averageSavingBySeed"] = delta.mean(2).tolist()
    d["pairedWins"] = (delta > 0).all(-1).sum(2).tolist()
    d["improved"] = bool((delta[:, -1, :, 0, 0].mean(1) > 0).all())
    d["unsafeRepeats"] = (v["maxHarm"] > 0.001).any(-1).sum(2).tolist()
    return d, {"index": index, "scores": scores, "estimates": est, **v}


def manifest(run, lock):
    template = json.loads(old.DEST.read_text())
    doc = {
        k: template[k] for k in (*KEYS, "axes", "cost", "archiveCostPerCell", "guard")
    }
    doc.update(run=run, registration=REG, source=lock, drawSource=LOCK)
    doc["axes"].update(
        draws="Stored in R5649, matched family rate size repeat row bit",
        averageSavingBySeed="seed size arm policy loss, previous minus current",
        pairedWins="seed size arm policy vs previous, both losses",
        unsafeRepeats="seed size arm policy",
    )
    if tuple(doc["fit"]) != centered.FIELDS or doc["guard"] != centered.GUARD:
        raise ValueError("Changed strength convention")
    return doc


def verify():
    prev.verify(old.DEST, LOCK)
    prev.verify(source.DEST, old.LOCK)
    prev.verify(trial.DEST, source.LOCK)


def report():
    verify()
    doc = manifest(5650, LOCK)
    raw = {}
    with (
        np.load(trial.RAW) as f,
        np.load(old.RAW) as previous,
        np.load(source.RAW) as frontier,
    ):
        draws = previous["draws"]
        for name in check.MODELS:
            k = name + "_"
            p = f[k + "predictions"][:, 1]
            est = compute(draws, p[:, source.RESET], p[:, source.COLUMNS], f["fitted"])
            np.testing.assert_allclose(
                est[..., 0], previous[k + "estimates"][..., 0], rtol=0, atol=1e-12
            )
            doc[name], v = describe(
                est, frontier[k + "scores"], f[k + "scores"][:, 1], previous[k + "mean"]
            )
            raw.update({k + key: x for key, x in v.items()})
    for k in ("transfer", "unique", "broadTransfer", "improved"):
        doc[k] = all(doc[n][k] for n in check.MODELS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(*report(), DEST, KEYS)
