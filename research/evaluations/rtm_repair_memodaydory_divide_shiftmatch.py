"""Test conditional threshold explanations after all five registered audits."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_shiftmatch import match
from rtm_repair_memodaydory_shiftmatch_check import verify

REG = "326ea6689ec326d8a31474a623686cbab5133b66"


def contrast(scores, yes, mask):
    if (
        type(scores) is not np.ndarray
        or scores.shape != (27, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or type(yes) is not np.ndarray
        or yes.shape != scores.shape[1:]
        or yes.dtype != np.bool_
        or type(mask) is not np.ndarray
        or mask.shape != (8, 4)
        or mask.dtype != np.bool_
        or mask.sum() != 12
    ):
        raise ValueError("Invalid 27-path conditional data")
    data = scores.reshape(27, 32, 2)
    allow = mask.ravel()
    for i, threshold in ((24, 0.4), (25, 0.8)):
        expected = np.where(allow[:, None], data[2] + np.float32(threshold), data[2])
        if not np.array_equal(expected.view(np.uint32), data[i].view(np.uint32)):
            raise ValueError(f"Direct path {i} differs from the fixed constant")
    outputs = {}
    for i in (2, 8):
        for label, goal in (("candidate", data[18] > 0), ("truth", yes.reshape(32, 2))):
            row = match(data[i], goal, allow)
            if not verify(data[i], goal, allow, row):
                raise ArithmeticError("Independent threshold calculation failed")
            if i == 2:
                for key, ref in (("unchanged", 2), ("small", 24), ("large", 25)):
                    if row[key] != int(((data[ref] > 0) != goal).sum()):
                        raise ArithmeticError("Measured mismatch count differs")
            outputs[f"start{i}_{label}"] = row
    return outputs


def report(folder, digest):
    from rtm_repair_memodaydory_divide_opposite import report as prior

    record = json.loads((folder / "opposite.json").read_text())
    if record.get("seal") != digest or record != prior(folder, digest):
        raise ValueError("Expected all five verified preceding audits")
    from rtm_repair_memodaydory_divide_prepare import TEST, targets

    raw = io.load(folder / "divide.json", digest)
    yes = targets(TEST)[0]
    rows = contrast(raw["scores"], yes, raw["signal"] & ~raw["numeric"])
    return {"registration": REG, "seal": digest, "verified": True, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
