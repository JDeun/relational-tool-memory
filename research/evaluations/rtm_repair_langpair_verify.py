"""R7023. Match translated requests to their source and replay four conditions."""

import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import rtm_repair_langpair_data as src
import rtm_repair_rolepanel_verify as prior
from rtm_repair_langpair_text import DESC_KO, EN_FROM_KO, KO_FROM_EN

audit, glass = prior.audit, prior.glass
io, PINS = src.io, src.PINS
DEST = src.file(7023, "verify")
KOREAN = SimpleNamespace(DESCRIPTIONS=DESC_KO, library=prior.tools.library)


def language(i):
    en, ko = (EN_FROM_KO, KO_FROM_EN) if i in (1, 3) else (prior.EN, prior.KO)
    return {"EN": en, "KO": ko, "tools": KOREAN if i >= 2 else prior.tools}


def panels(original, data):
    """Recover target and version by source text, independently of the shuffle."""
    if any(
        not np.array_equal(data[k], v)
        for k, v in original.items()
        if k not in ("route", "prompt")
    ):
        raise ValueError("Changed calibration, pairing or intervention")
    if any(data[k].shape != (3, 64, 2) for k in ("route", "prompt")):
        raise ValueError("Missing translated display")
    side = glass.requested(original, **language(0))
    lang, version = [], []
    for i, row in enumerate(original["route"]):
        request = row[0].splitlines()[2]
        k = int(request.startswith("요청: "))
        target = original["pair"][i, side[i]]
        lang.append(k)
        version.append(
            (prior.EN, prior.KO)[k][target].index(request.partition(": ")[2])
        )
    lang, version = np.array(lang), np.array(version)
    result = [original]
    for j in (1, 2, 3):
        item = {**data, "route": data["route"][j - 1], "prompt": data["prompt"][j - 1]}
        # requested checks both candidate headers, markers and the question suffix.
        if not np.array_equal(glass.requested(item, **language(j)), side):
            raise ValueError("Translation moved the target operation")
        for t, row in enumerate(item["route"]):
            if j == 2:
                want = original["route"][t, 0].splitlines()[2]
            else:
                target = original["pair"][t, side[t]]
                prefix, translations = (
                    ("Request: ", EN_FROM_KO) if lang[t] else ("요청: ", KO_FROM_EN)
                )
                want = prefix + translations[target][version[t]]
            if row[0].splitlines()[2] != want:
                raise ValueError("Wrong paired translation")
        result.append(item)
    return result, side, lang, version


def capture(raw, i):
    """Ordinary checks bracket all three panels and have no panel dimension."""
    result = {}
    for key, value in raw.items():
        if key.startswith("ordinary"):
            if value.shape != (6,):
                raise ValueError("Wrong ordinary check count")
            result[key] = value
        elif value.shape[:1] == (3,):
            result[key] = value[i]
        else:
            raise ValueError("Missing capture panel")
    return result


def geometry(raw, baseline, scale):
    """Compare against the QR-verified R7013/14 axes and actual write budgets."""
    for key in ("axes", "splitAxes"):
        if not np.array_equal(raw[key], baseline[key]):
            raise ValueError("Changed write axes")
    for mode, shape in (("shared", (1024,)), ("blank", (128,)), ("physical", (3, 128))):
        status = audit.read(raw, mode + "StatusChange", (*shape, 2))
        cue = audit.read(raw, mode + "Change", shape)
        active = mode != "blank"
        if (
            abs(status - active * scale).max() > 1e-6
            or abs(cue - active * 0.08).max() > 1e-6
        ):
            raise ValueError("Changed write budget")


def paired(score, side, lang, version):
    """Place each primary ticket in the cell defined by its displayed language."""
    expected = np.empty((2, 2, 2, 21, 64))
    k = audit.flip.C.index(Fraction(3, 10))
    for i in range(4):
        shown = 1 - lang if i in (1, 3) else lang
        for key, want in (("lang", shown), ("side", side), ("version", version)):
            if not np.array_equal(score[key][i], want):
                raise ValueError(f"Changed {key} for panel {i}")
        for t, label in enumerate(shown):
            expected[label, i // 2, ..., t] = score["rate"][i, k, 0, ..., t]
    error = abs(audit.read(score, "paired", expected.shape) - expected)
    if error.max() > 1e-12:
        raise ValueError("Mismatched paired tickets")
    return error.max(-1)


def verify(old, training, original, data, count, baseline, captures, policy, score):
    items, side, lang, version = panels(original, data)
    if not np.array_equal(policy["coef"], np.stack([original["coef"]] * 4)):
        raise ValueError("Changed role calibration")
    reports = []
    for i, item in enumerate(items):
        current = baseline if i == 0 else [capture(raw, i - 1) for raw in captures]
        if i:
            for j, raw in enumerate(current):
                geometry(raw, baseline[j], glass.status.SCALE[j])
        p = {key: v[i] for key, v in policy.items()}
        targets = {key: score[key][i] for key in ("rate", "brier")}
        reports.append(
            audit.verify(old, training, item, count, current, p, targets, **language(i))
        )
    errors = paired(score, side, lang, version)
    result = {key: np.stack([r[key] for r in reports]) for key in reports[0]}
    result.update(
        pairedError=errors,
        maxError=np.asarray(max(result["maxError"].max(), errors.max())),
        checked=np.asarray(result["checked"].sum()),
        decisions=np.asarray(result["decisions"].sum()),
        passed=np.asarray(result["passed"].all()),
    )
    return result


def report():
    old = io.load(glass.src.DEST, PINS[6988])
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    original = io.load(prior.src.DEST, PINS[7012])
    data = io.load(src.DEST, PINS[7018])
    policy = io.load(src.file(7021, "policy"), PINS[7021])
    score = io.load(src.file(7022, "score"), PINS[7022])
    for n, name, stacked in ((7015, "policy", policy), (7016, "score", score)):
        previous = io.load(prior.src.file(n, name), PINS[n])
        for key, v in previous.items():
            if stacked[key].shape != (4, *v.shape) or not np.allclose(
                stacked[key][0], v, rtol=0, atol=1e-12
            ):
                raise ValueError(f"Changed baseline {key}")
    training, baseline, captures = [], [], []
    for j, name in enumerate(src.MODELS):
        training.append(io.load(glass.src.file(6989 + j, name), PINS[6989 + j]))
        raw = io.load(prior.src.file(7013 + j, name), PINS[7013 + j])
        unit = io.load(glass.status.file(6899 + j, name), PINS[6899 + j])["unit"]
        glass.geometry(raw, unit, glass.status.SCALE[j])
        baseline.append(raw)
        path = src.file(7019 + j, name)
        captures.append(io.load(path, PINS[7019 + j]))
        meta = json.loads(path.read_text())
        prior_meta = json.loads(prior.src.file(7013 + j, name).read_text())
        if meta["physicalMode"] != "shared" or any(
            meta[k] != prior_meta[k]
            for k in ("name", "block", "read", "revision", "ids", "axisSeed")
        ):
            raise ValueError("Backbone or intervention changed")
    return {
        "run": 7023,
        "registration": src.REG,
        "sources": [
            PINS[i]
            for i in (
                6899,
                6900,
                6926,
                6988,
                6989,
                6990,
                7012,
                7013,
                7014,
                7015,
                7016,
                7018,
                7019,
                7020,
                7021,
                7022,
            )
        ],
        "layout": "Reconstruct each source intent and paired translation by text. Verify axes, interventions, role probabilities, choices and ticket rates in four conditions. Paired error by request language, description language, model and reader. Ordinary probes bracket each full run.",
    }, verify(old, training, original, data, count, baseline, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
