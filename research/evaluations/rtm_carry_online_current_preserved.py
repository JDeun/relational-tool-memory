"""R2146. Keep the pre-observation wait and recovery masses for branching."""

import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_repair_inputs as replay
import torch

twin = replay.twin
model = twin.model


class Preserved(twin.Twin):
    def __init__(self, args, slots, bits):
        super().__init__(args, slots, bits)
        self.hazards = args[4]
        self.wait = twin.exact.START[:, None] * args[0]

    def observe(self, t, check, fixed, normal, positive):
        if check:
            if self.j:
                self.wait = twin.exact.advance(self.wait)
            self.before = fixed.copy()
        super().observe(t, check, fixed, normal, positive)

    def record(self, t, wait, old_mass, total, hit):
        if self.check:
            alt, _, n, pos, changed, success, normal = self.branch
            np.testing.assert_array_equal(self.wait * normal, wait)
            den = (self.wait * n).sum() + (self.before * n).sum() + changed.sum()
            success += ((self.wait + self.before) * pos).sum()
            twin.timeline.Timeline.record(alt, t, self.wait * n, changed, den, success)
            self.other[self.j] = alt.x[self.j]
            self.prob[self.j] = den / (total + den)
            del self.branch, self.before
        twin.timeline.Timeline.record(self, t, wait, old_mass, total, hit)
        if t + 1 < len(self.rows):
            self.wait = wait / total
            self.wait *= 1 - self.hazards[t].sum()


def branch(args, slots, bits):
    obs = Preserved(args, slots, bits)
    with patch.object(twin.compact, "update", obs.capture):
        twin.compact.compact(
            args, slots, bits, buckets=4, assign=twin.old.partition, trace=obs
        )
    return obs


def report(lock):
    assert model.sha(replay.PATH) == lock
    assert model.sha(twin.timeline.PATH) == twin.prior.trace.trial.prior.LOCK
    assert model.sha(twin.old.PATH) == twin.timeline.SOURCE
    with np.load(twin.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    with np.load(replay.PATH) as f, np.load(twin.timeline.PATH) as g:
        direct = f["x"][:, :, 0]
        clean = g["test_x"][:, 0]
        old = f["audit"].tolist()
        q = f["q"]
    actual = np.empty_like(clean)
    other = np.empty_like(direct)
    prob = np.empty_like(q)
    for i, (args, slots, bits) in enumerate(twin.timeline.held_rows(saved)):
        obs = branch(args, slots, bits)
        actual[i], other[i], prob[i] = obs.x, obs.other, obs.prob
    results = {
        "original": float(abs(clean - actual).max()),
        "alternative": float(abs(direct - other).max()),
    }
    return {
        "run": 2146,
        "source": lock,
        "histories": len(clean),
        "checks": int(prob.size),
        "oldAudit": old,
        "maxError": results,
        "probabilityError": float(abs(prob + q - 1).max()),
        "pass": max(results.values()) <= 1e-12,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
