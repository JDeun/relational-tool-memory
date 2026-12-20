"""R5911. Replay two pinned archives, previous purchases and the noisy channel."""

import json

import numpy as np
import rtm_identifier_verify as replay
import rtm_noisy_score as score


def main():
    plan = score.plan
    lock = score.locks.PINS
    _, v = plan.report()
    replay.compare(plan.DEST, lock[5909], v)
    meta, raw = score.report()
    replay.compare(score.DEST, lock[5910], raw)
    saved = json.loads(score.DEST.read_text())
    assert saved["passesStable"] == meta["passesStable"]
    # Five policies have no access to the data-generating error index.
    for k in ("mask", "rate"):
        np.testing.assert_array_equal(
            v[k][:5], np.broadcast_to(v[k][:5, :, :1], v[k][:5].shape)
        )
    pred = v["prediction"][:, :5]
    np.testing.assert_array_equal(pred, np.broadcast_to(pred[:, :, :, :1], pred.shape))
    np.testing.assert_array_equal(v["mask"][3], v["mask"][1])
    assert not v["mask"][4, 2:].any()
    assert not v["mask"][5, :, 3:].any()
    assert meta["auditError"] <= 1e-12
    print(
        "Verified the prior purchases, policy visibility and 1,728 integrated tool costs."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
