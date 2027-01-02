"""R6196. Strong comparison using a finer shared posterior grid."""

import rtm_repair_switch_online as online

kernel = online.kernel
plan = online.plan
io = plan.io
PINS = plan.PINS
DEST = plan.data.file(6196, "switch-dense")


def report():
    a, s, b = kernel.prepare()
    out = {}
    for pre in plan.COHORTS:
        k, r = kernel.build(pre, a, s, b, dense=True)
        y, _, last = online.paths(k, r, a["fine"], a["schedule"])
        out[pre + "_metrics"] = y
        out[pre + "_last"] = last
        out[pre + "_kernel"] = k
        out[pre + "_reward"] = r
    return {
        "run": 6196,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6193, 6175, 6180)],
        "arms": plan.DENSE,
        "metrics": online.METRICS,
        "layout": "129-state analogue of R6194 and R6195. Per-step metrics, both conditional transition maps and the final distribution are retained.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
