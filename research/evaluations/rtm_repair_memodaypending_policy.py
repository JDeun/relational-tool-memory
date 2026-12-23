"""R8799. Keep one provisional signal use per arm and stream until release."""

import numpy as np
import rtm_repair_memodaypending_data as data
from rtm_repair_memodayspare_policy import decide, stream


class Pending:
    def __init__(self, n):
        self.release = np.zeros((2, n), dtype=np.int64)
        self.triggers = []

    def __call__(self, groups, tie, totals, agreements):
        t = len(self.triggers)
        visible = agreements.copy()
        visible[:, 5:] &= (t >= self.release)[None]
        calls, use, checked = decide(groups, tie, totals, visible)
        # Ordinary uses are never suppressed by an unresolved signal.
        _, base, _ = decide(groups, tie, totals, np.zeros_like(agreements))
        active = use[5:].any(-1) & ~base[5:].any(-1)
        if np.any(active & (self.release > t)):
            raise ValueError("Re-entry before confirmation")
        self.release[active] = t + data.prior.DELAY
        self.triggers.append(active)
        return calls, use, checked


def report():
    obs = data.read(8798)
    rows = []
    for i, seeds in enumerate(data.SETS):
        rule = Pending(len(seeds))
        with data.prior.channel(seeds) as events:
            logs = stream(data.row(obs, i), events, selector=rule)
        logs["trigger"] = np.stack(rule.triggers, axis=2).astype(np.int8)
        rows.append(logs)
    for k, v in data.prior.read(8791).items():
        np.testing.assert_array_equal(rows[0][k][:5], v[:5])
    return {
        "run": 8799,
        "registration": data.REG,
        "sources": [data.PINS[8798], data.PINS[8791]],
        "arms": data.ARMS,
        "layout": "New histories are run end to end. Trigger marks adoption based on recent stable probes alone, by 16/4 windows.",
    }, data.pack(rows)


if __name__ == "__main__":
    data.io.save(data.file(8799, "policy"), *report())
