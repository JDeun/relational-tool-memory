"""R6453. Separate sensitivity to tools from Monte Carlo uncertainty."""

import numpy as np
import rtm_repair_ordered_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6453, "cluster")


def sensitivity(tickets, draws, family):
    tools = np.stack([tickets[..., family == i, :].mean(-2) for i in range(6)], -1)
    leave = (tools.sum(-1, keepdims=True) - tools) / 5
    margin = np.stack([score.gates(leave[..., f])["margin"] for f in range(6)], -1)
    ref = score.gates(tickets.mean(-2))["winners"]
    paired = []
    for j in range(2):
        ix = np.broadcast_to(
            ref[:, :, None, :, j, None], (*draws.shape[:2], 1, *draws.shape[-2:])
        )
        paired.append(draws[:, :, 0] - np.take_along_axis(draws, ix, axis=2)[:, :, 0])

    def se(x):
        return x.std(-1, ddof=1) / np.sqrt(x.shape[-1])

    return {
        "tool": tools,
        "leave": leave,
        "leaveMargin": margin,
        "se": se(draws),
        "gapSE": np.stack([se(m) for m in paired], -1),
    }


def report():
    a = io.load(score.data.DEST, PINS[6445])
    y = io.load(score.DEST, PINS[6452])
    check = sensitivity(y["tickets"], y["draws"], a["family"])
    np.testing.assert_allclose(check["tool"].mean(-1), y["rate"], atol=1e-12, rtol=0)
    lang = np.stack(
        [y["tickets"][..., y["language"] == j, :].mean(-2) for j in (0, 1)], -1
    )
    return {
        "run": 6453,
        "registration": score.data.REG,
        "sources": [PINS[6445], PINS[6452]],
        "layout": "Last axis tool or language. Leave-one-tool comparisons reselect the best comparator among the remaining tools. Monte Carlo SE uses 512 independent draw blocks per group. Paired SE uses the two winners fixed at full-sample values and omits selection uncertainty.",
    }, {"language": lang, **check}


if __name__ == "__main__":
    io.save(DEST, *report())
