"""Joint threshold diagnostics only after both Dory panels have passed replay."""

import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_offset import COLUMNS, REG, ROOT, bounds, grid
from rtm_repair_memodaydory_offsetcheck import audit

OLD = io.ROOT / "rtm-dory2-cpu-formula-ac13cb28d"
OLD_SEAL = "5188387c27cbda52acc20024173fa4f66a21f192e28e6fcc9dc232462f7047f4"
NEW = io.ROOT / "rtm-dory2-cpu-brief-403bbd3bc"
# Previous control, new control, same-format new RTM and physically timed shift.
MAPPING = ((15, 2, 8, 28), (20, 7, 8, 29), (15, 15, 21, 30), (20, 20, 21, 31))


def _first(mask):
    return int(mask.argmax()) if mask.any() else -1


def _limits(past, target, current, rtm, truth, shifted):
    scores = np.concatenate([past, current]).astype(np.float64)[None, :]
    goal = np.concatenate([target, rtm])[None, :]
    outcome = truth[None, :]
    table = bounds(scores, goal, outcome)
    audit(scores, goal, outcome, table)
    curve = table[0]
    if curve[0, 0] < 0 or not np.array_equal(past + np.float32(0.8) > 0, target):
        raise ArithmeticError("Old controls no longer reproduce the recorded decisions")
    predicted = current + np.float32(0.8)
    if not np.array_equal(predicted.view(np.uint32), shifted.view(np.uint32)):
        raise ArithmeticError("Measured offset disagrees with the independent replay")
    answer = shifted > 0
    # Exact real offset 4/5. FP32 times five is exactly representable in FP64.
    exact = current.astype(np.float64) * 5 > -4
    wrong = int((rtm != truth).sum())
    changes = np.r_[True, (np.diff(curve, axis=0) != 0).any(axis=1)]
    return {
        "rows": len(current),
        "rtmErrors": wrong,
        "rawErrors": int(((current > 0) != truth).sum()),
        "measuredErrors": int((answer != truth).sum()),
        "measuredDisagreement": int((answer != rtm).sum()),
        "differentFromExactFourFifths": int((answer != exact).sum()),
        "firstExactMatch": _first(curve[:, 0] == 0),
        "firstBestImitation": _first(curve[:, 0] == curve[-1, 0]),
        "firstBestAccuracy": _first(curve[:, 2] == curve[-1, 2]),
        "firstAtLeastRTM": _first(curve[:, 2] <= wrong),
        # Store every change point. From each k through the next change the row is constant.
        "curve": np.column_stack((np.flatnonzero(changes), curve[changes])).tolist(),
    }


def compare(old, new, truth, layout):
    if (
        old.shape != (28, 8, 4, 2)
        or new.shape != (32, 8, 4, 2)
        or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (old, new))
        or truth.shape != (8, 4, 2)
        or truth.dtype != bool
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError(
            "Require both complete panels, binary labels and a question permutation"
        )
    records = []
    for prior, source, reference, measured in MAPPING:
        for controls in ((prior,), (15, 20)):
            past = old[list(controls)].ravel()
            target = np.tile(old[21].ravel() > 0, len(controls))
            slices = []
            for omit in (None, *range(8)):
                mask = np.ones((8, 4), bool) if omit is None else layout // 4 != omit

                def take(i, mask=mask):
                    return new[i, mask].ravel()

                result = _limits(
                    past,
                    target,
                    take(source),
                    take(reference) > 0,
                    truth[mask].ravel(),
                    take(measured),
                )
                slices.append({"omittedScenario": omit, **result})
            records.append(
                {
                    "oldControls": list(controls),
                    "oldRows": len(past),
                    "newControl": source,
                    "newRTM": reference,
                    "offsetArm": measured,
                    "slices": slices,
                }
            )
    return records


def _require_reports(folder, seal):
    if not all((folder / f"{k}.json").is_file() for k in ("scores", "check", "detail")):
        raise FileNotFoundError("Awaiting completed primary reports")
    saved = {
        k: json.loads((folder / f"{k}.json").read_text())
        for k in ("scores", "check", "detail")
    }
    if (
        saved["check"].get("seal") != seal
        or saved["detail"].get("seal") != seal
        or saved["check"].get("reproduced") is not True
        or not saved["scores"].get("hits")
        or saved["scores"]["hits"] != saved["check"].get("hits")
    ):
        raise ValueError(
            "Require primary scores, verified scores and detail from this seal"
        )
    return saved["detail"]


def physical(folder, seal, grid_seal):
    if Path(folder).resolve() != NEW.resolve():
        raise ValueError("Incorrect panel")
    new_detail = _require_reports(NEW, seal)
    old_detail = _require_reports(OLD, OLD_SEAL)
    if grid(ROOT, grid_seal) != json.loads((ROOT / "grid.json").read_text()):
        raise ValueError("Missing grid audit")
    from rtm_repair_memodaydory_brief_score import report as current
    from rtm_repair_memodaydory_formula_score import report as previous

    for report, path, digest, stored in (
        (previous, OLD, OLD_SEAL, old_detail),
        (current, NEW, seal, new_detail),
    ):
        if (
            json.loads(json.dumps(report("detail", path, digest), allow_nan=False))
            != stored
        ):
            raise ValueError("Saved detail does not replay")

    from rtm_repair_memodaydory_brief_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import design, targets

    old = json.loads((OLD / "formula.json").read_text())
    new = json.loads((NEW / "brief.json").read_text())
    for k in (
        "checkpoint",
        "weights",
        "frozen",
        "backend",
        "threads",
        "chunk",
        "loops",
        "layer",
    ):
        if old[k] != new[k]:
            raise ValueError("Incompatible settings")
    for a, b, c, d in MAPPING:
        for i, j in ((a, b), (a, d), (21, c)):
            if (
                old["priorArms"][i] != new["priorArms"][j]
                or old["scoreSources"][i] != new["scoreSources"][j]
            ):
                raise ValueError("Unpaired base path")
    past = io.load(OLD / "formula.json", OLD_SEAL)["scores"]
    now = io.load(NEW / "brief.json", seal)["scores"]
    rows = compare(past, now, targets(TEST)[0], design(TEST)[1])
    return {
        "registration": REG,
        "priorSeal": OLD_SEAL,
        "seal": seal,
        "gridSeal": grid_seal,
        "oldRTM": 21,
        "columns": ["firstBudget", *COLUMNS],
        "comparisons": rows,
    }
