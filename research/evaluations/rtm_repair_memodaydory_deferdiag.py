"""Post-score diagnosis. No change to the selected answers or registered tests."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_defer import ARMS, PAIR
from rtm_repair_memodaydory_deferscore import BANK
from rtm_repair_memodaydory_modcheck import _targets

SEAL = "c7c904f618ca11f6979c20ebd9c7de723461bb9acd80bbf9cb4650f006be4d16"


def switches(a, b, correct, conflict, responsive):
    """Answer sets a (old), b (new); average counts within groups of 32."""
    if not (
        a.shape == b.shape == correct.shape
        and a.dtype == b.dtype == correct.dtype == np.bool_
    ):
        raise ValueError("Incompatible answer masks")
    if not (a.sum(-1) == b.sum(-1)).all():
        raise ValueError("Coverage differs")
    enter = b & ~a
    leave = a & ~b

    def total(x):
        # [arm, history, copy, twin, orientation, site] -> [arm, copy]
        return x.sum(-1).mean((1, 3, 4))

    result = {}
    for tag, part in (
        ("all", True),
        ("conflict", conflict),
        ("invariant", ~conflict),
        ("responsive", responsive),
        ("unchanged", ~responsive),
    ):
        for name, mask in (("entered", enter), ("left", leave)):
            result[tag + "_" + name] = total(mask & part)
            result[tag + "_" + name + "_correct"] = total(mask & part & correct)
    np.testing.assert_array_equal(result["all_entered"], result["all_left"])
    for tag in ("entered", "left", "entered_correct", "left_correct"):
        for first, second in (("conflict", "invariant"), ("responsive", "unchanged")):
            np.testing.assert_allclose(
                result[first + "_" + tag] + result[second + "_" + tag],
                result["all_" + tag],
                rtol=0,
                atol=1e-12,
            )
    return result


def diagnose(folder, prior):
    card = json.loads((folder / "scores.json").read_text())
    if (
        card["seal"] != SEAL
        or not json.loads((folder / "check.json").read_text())["reproduced"]
    ):
        raise ValueError("Verify the registered results first")
    bank = io.load(folder / "measure.json", BANK)
    raw = io.load(prior / "pair.json", PAIR)
    frozen = io.load(folder / "seal.json", SEAL)
    labels, invariant, _, _ = _targets(bank, frozen["index"])
    correct = frozen["pred"][..., 1, :, :] == labels[:, None]
    points = raw["scores"].reshape(7, 32, 2)[:, frozen["index"]] > 0
    responsive = (points[..., 0] != points[..., 1])[:, None, None, None, None, :]
    old, new = frozen["keep"][[2, 4], ..., 1, :, :]
    changed = switches(old, new, correct, ~invariant, responsive)
    expected = np.asarray(card["metrics"]["hits"])[[2, 4], :, :, 1]
    np.testing.assert_array_equal(
        changed["all_entered_correct"] - changed["all_left_correct"],
        expected[1] - expected[0],
    )

    # Keep each policy's actual subset fixed, replace ONLY the chosen source
    # with the ground truth. Even this cannot repair nonresponsive errors.
    actual = (bank["truth"][:, :, None, :] < 0) ^ np.array([False, True])[:, None]
    oracle = (
        np.where(
            actual, points[:, None, None, None, :, 1], points[:, None, None, None, :, 0]
        )
        == labels
    )
    oracle = oracle[:, :, None]
    for tag, keep in (("margin", old), ("weighted", new)):
        for direction, change in (
            ("rescued", oracle & ~correct),
            ("harmed", correct & ~oracle),
        ):
            if (change & ~responsive).any():
                raise ValueError("Source changed a constant answer")
            changed[tag + "_" + direction] = (change & keep).sum(-1).mean((1, 3, 4))
        changed[tag + "_perfectSource"] = (oracle & keep).sum(-1).mean((1, 3, 4))
        measured = expected[int(tag == "weighted")]
        np.testing.assert_array_equal(
            changed[tag + "_perfectSource"],
            measured + changed[tag + "_rescued"] - changed[tag + "_harmed"],
        )
    return {
        "seal": SEAL,
        "arms": ARMS,
        "layout": "Post-score only. Per 32, stale phase by arm and copy rate. Entered and left relative to absolute margin. Responsive means endpoint signs differ. Perfect-source diagnosis uses target knowledge on unchanged retained sets.",
        "metrics": {k: v.tolist() for k, v in changed.items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            diagnose(Path(sys.argv[1]), Path(sys.argv[2])),
            sort_keys=True,
            allow_nan=False,
        )
    )
