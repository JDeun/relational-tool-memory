"""R6315. Exploratory routing on the same scored tools, no new adoption test."""

import numpy as np
import rtm_repair_offset_detail as detail
import rtm_repair_stream_check as ref

score = detail.score
io = detail.io
PINS = detail.PINS
data = detail.data
DEST = data.file(6315, "route")


def report():
    a = io.load(data.DEST, PINS[6304])
    x = io.load(score.policy.DEST, PINS[6309])
    y = io.load(score.DEST, PINS[6311])
    g = io.load(detail.DEST, PINS[6314])["groups"]
    conflict = a["cases"][:, 0] != a["cases"][:, 1]
    # The gate can see the links but has no access to the topic or future
    # outcome. It is applied to the external comparisons as well.
    decision = np.where(conflict[:, None], x["choice"][:, :, 5:6], x["choice"])
    value = ref.expected(y["topic"], a["cases"], decision, y["law"])
    pooled = value.mean((3, 4, 5))
    tools = np.stack(
        [value[:, :, :, a["family"] == f].mean((3, 4, 5)) for f in range(6)], -1
    )
    np.testing.assert_allclose(
        pooled, 0.5 * (g[:, :, :, 0] + g[:, :, 5:6, 1]), atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(decision[:, :, 5], x["choice"][:, :, 5])
    gain = pooled[:, :, 0] - y["pooled"][:, :, 0]
    external = np.maximum(y["pooled"][:, :, 5:].max(-1), pooled[:, :, 5:].max(-1))
    return {
        "run": 6315,
        "postHoc": PINS[6314],
        "sources": [PINS[i] for i in (6304, 6309, 6311, 6314)],
        "arms": score.policy.ARMS,
        "layout": "Every agreement method backed by the same direct raw decision in conflicts. Scores on the original sample only, no held-out gate validation. External best across unchanged and routed controls.",
    }, {
        "pooled": pooled,
        "tools": tools,
        "gain": gain,
        "external": external,
        "vsBest": pooled[:, :, 0] - external,
        "vsPrior": pooled[:, :, 0] - y["pooled"][:, :, 1],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
