"""Check when the model expects a five-point RMS posterior shift."""

import json

import rtm_repair_memodaydory_stonehilltern as prior

SEEDS = range(358301001, 358301009)


class Policy(prior.Policy):
    arms = (*prior.Policy.arms, "original", "urgent")

    def __init__(self):
        self.log = []

    def choices(self, t, scores, row, params):
        original = super().choices(t, scores, row, params)
        gains = [v[0] for v in scores]
        hits = [v[1] for v in scores]
        self.log.append((t, max(gains), max(hits)))
        active = t == 16 or max(gains) >= 0.0025
        return dict(
            original,
            original=original["memory"],
            memory=prior.first_best(gains) if active else None,
            answer=prior.first_best(hits) if active else None,
            urgent=prior.first_best(hits) if t == 16 or max(hits) >= 0.10 else None,
        )


def study(seeds):
    policy = Policy()
    z = prior.study(seeds, policy)
    m = len(z["gold"])
    assert len(policy.log) == 15 * m
    for i in range(m):
        steps = policy.log[i::m]
        assert [s[0] for s in steps] == list(range(2, 17))
        for key, col, bound in (("memory", 1, 0.0025), ("urgent", 2, 0.10)):
            when = next((v[0] for v in steps if v[col] >= bound), 16)
            t, k, _, _, _, _, scores = z["checks"][key][i]
            assert t == when and k == prior.first_best([v[col - 1] for v in scores])
    z["opportunities"] = [policy.log[i::m] for i in range(m)]
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
