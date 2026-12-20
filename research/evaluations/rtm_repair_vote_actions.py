"""R6143. Execute one protocol at a time and repair only the common five settings."""

import numpy as np
import rtm_repair_vote_audit as audit
import rtm_repair_vote_observe as env

plan = env.plan
io = plan.io
PINS = plan.PINS
data = plan.data
DEST = plan.file(6143, "vote-actions")


def apply(a, tape, layout):
    s = str(layout)
    src = plan.SOURCES[layout]
    bits, trace, p = (a[k + s] for k in ("bits", "trace", "prob"))
    for r, j in np.ndindex(p.shape[:2]):
        audit.verify(src, bits, trace[r, j], p[r, j])
    # Follow only the purchased prefix. The policy table is constant over
    # all completions of that prefix. Unknown entries stay at -1.
    reports = tape["report" + s]
    truth_if_first = a["expected"][:, 0, :3]
    prob = np.empty((*p.shape[:2], *reports.shape[:2]))
    bought = np.full((*prob.shape, 3), -1, np.int8)
    seen = np.full_like(bought, -1)
    for r, j in np.ndindex(p.shape[:2]):
        active = [(np.arange(len(bits)), np.ones(reports.shape[:2], bool))]
        for depth in range(4):
            following = []
            for ids, mask in active:
                k = trace[r, j, ids[0], depth] if depth < 3 else -1
                if k == -1:
                    prob[r, j][mask] = p[r, j, ids[0]]
                    continue
                bought[r, j, ..., depth][mask] = k
                rows, cols = np.nonzero(mask)
                answer = reports[rows, cols, k]
                seen[r, j, rows, cols, depth] = answer
                support = answer == truth_if_first[rows, k]
                for y in (False, True):
                    nxt = np.zeros_like(mask)
                    yes = support == y
                    nxt[rows[yes], cols[yes]] = True
                    if nxt.any():
                        following.append((ids[bits[ids, k] == y], nxt))
            active = following
    np.testing.assert_array_equal(prob, p[:, :, tape["row" + s]])
    forecast = np.where(
        a["expected"][None, None, :, 0, None, 3:], prob[..., None], 1 - prob[..., None]
    )
    first = forecast >= 0.5
    pairs = data.data.identical.pairs()
    receipts = []
    for i, (k, rule, _) in enumerate(data.CONDITIONS):
        receipts.extend(
            data.call(pairs[k], rule, x, 2, int(not choice))
            for row in first[:, :, i].reshape(-1, 5)
            for choice, x in zip(row, a["query"][3:], strict=True)
        )
    text, ix = np.unique(receipts, return_inverse=True)
    index = ix.reshape(
        len(data.CONDITIONS), *prob.shape[:2], prob.shape[-1], 5
    ).transpose(1, 2, 0, 3, 4)
    return {
        "prob": prob,
        "trace": bought,
        "seen": seen,
        "first": first,
        "text": text,
        "index": index,
        "success": text[index] == "",
    }


def report():
    a = io.load(plan.DEST, PINS[6141])
    tape = io.load(env.DEST, PINS[6142])
    results = {}
    for i in range(2):
        results.update({k + str(i): x for k, x in apply(a, tape, i).items()})
    return {
        "run": 6143,
        "registration": plan.REG,
        "sources": [PINS[6141], PINS[6142]],
        "arms": plan.ARMS,
        "layout": "Assumed error, policy, condition, error pattern, then purchase slot or held case. Unseen responses -1. Miscalibration reuses the same decisions with different truth weights.",
    }, results


if __name__ == "__main__":
    io.save(DEST, *report())
