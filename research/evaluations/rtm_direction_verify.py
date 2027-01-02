"""R5908. Replay saved reads from R5903-5907 on CPU with the actual tool calls."""

import json

import numpy as np
import rtm_direction_score as score
import rtm_identifier_verify as replay

plan = score.plan
pins = plan.pins


def main():
    replay.compare(plan.data.DEST, pins[5903], plan.data.report()[1])
    meta, v = plan.report()
    replay.compare(plan.DEST, pins[5906], v)
    for i, checks in enumerate(meta["audit"]):
        assert checks["offLogitMax"] == 0
        print(5904 + i, pins[5904 + i], checks)
    stored = json.loads(plan.DEST.read_text())
    for k in ("run", "registration", "sources", "models", "arms", "rules"):
        assert stored[k] == json.loads(json.dumps(meta[k]))
    final, raw = score.report()
    replay.compare(score.DEST, pins[5907], raw)
    assert json.loads(score.DEST.read_text())["candidate"] == final["candidate"]
    # Difference in mean cost and uncertainty from the saved tool totals alone.
    d = raw["tool"][:, :, 1:] - raw["tool"][:, :, :1]
    avg = d.mean(-1)
    se = np.sqrt(np.square(d - avg[..., None]).sum(-1) / (12 * 11))
    np.testing.assert_allclose(avg, raw["delta"][:, :, 1:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(se, raw["se"][:, :, 1:], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        (avg >= 0.005) & (avg > 2 * se), raw["passes"][:, :, 1:]
    )
    assert bool(raw["passes"][:, 0, 1:].all()) == final["candidate"]
    print("Verified five archives, two direction fits and both eight-way comparisons.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
