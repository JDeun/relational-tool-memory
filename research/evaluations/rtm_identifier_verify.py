"""CPU-only replay of pinned identifier plans, conditional risks and local tool responses."""

import json

import numpy as np
import rtm_identifier_history as history
import rtm_identifier_once_score as once
import rtm_identifier_score as fixed
import rtm_identifier_strength_score as signed

io = fixed.io
SOURCE = "b1b53860a44c8d0d1fb72f0e85149baf53d9070570f168437c368c0324533f64"
FILTER = "afd155dcf5ba7fe2e64a1ad04789e8fa43dcedfe1cc9ee901e75721f11b7862d"
FINAL = "585f9730b7f9584f9010723c68da88d61e5a61487b6fdc953f3ff750ffdc579b"


def compare(path, sha, test):
    saved = io.load(path, sha)
    if saved.keys() != test.keys():
        raise ValueError("Columns changed")
    for k, old in saved.items():
        new = np.asarray(test[k])
        if old.shape != new.shape:
            raise ValueError(k)
        if old.dtype.kind == "f":
            np.testing.assert_allclose(
                new, old, rtol=1e-10, atol=1e-10, equal_nan=False, err_msg=k
            )
        else:
            np.testing.assert_array_equal(new, old, err_msg=k)
    print(path.name, sha, len(saved), flush=True)


def main():
    data = fixed.frozen.data
    _, records, _, inputs = data.report()
    compare(data.DEST, fixed.trial.OLD, records)
    compare(data.TEXT, fixed.frozen.INPUT, inputs)
    compare(fixed.frozen.DEST, fixed.LOCK, fixed.frozen.report()[1])
    compare(fixed.DEST, SOURCE, fixed.report()[1])
    compare(history.DEST, FILTER, history.report()[1])
    compare(signed.frozen.DEST, signed.LOCK, signed.frozen.report()[1])
    meta, raw = signed.report()
    compare(signed.DEST, FINAL, raw)
    if meta["adopt"] != json.loads(signed.DEST.read_text())["adopt"]:
        raise ValueError("Decision")
    compare(once.frozen.DEST, once.LOCK, once.frozen.report()[1])
    compare(
        once.DEST,
        "d06a4763c6a72f5048f7c5d9670bdde8bf95e99e9acf49d0a8e8640a15ec5563",
        once.report()[1],
    )
    print("Checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
