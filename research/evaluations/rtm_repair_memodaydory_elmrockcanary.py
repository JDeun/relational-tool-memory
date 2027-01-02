"""Compare the observed mode shift with the change proposed by the readout."""

import json

import rtm_repair_memodaydory_mistcanopyrail as previous

SEEDS = range(394501001, 394501009)


class Selective(previous.Fraction):
    name = "selective"

    def rules(self):
        return [
            *range(0, 18, 3),
            *(prefix + str(i) for prefix in ("above", "below") for i in range(6)),
            18,
            "trained",
        ]

    def rate(self, rule, alpha, gain, now, factor, info):
        if isinstance(rule, str) and rule.startswith(("above", "below")):
            boundary = 2.0 ** (int(rule[-1]) - 3)
            tilt = (now * (factor - 1.0).abs()).sum(1)
            high = info[:, 3] + 1.0e-12 >= tilt * boundary
            return (high if rule.startswith("above") else ~high).to(alpha.dtype)
        return super().rate(rule, alpha, gain, now, factor, info)

    def fit(self, init, candidates, gold):
        report = super().fit(init, candidates, gold)
        fixed = [*range(6), 18]
        values = report["objective"]
        best = min(values[k] for k in fixed)
        self.constant = next(k for k in fixed if values[k] <= best + 1.0e-12)
        return dict(**report, constant=self.constant)

    def controls(self):
        index = self.index
        alt = index + 6 if 6 <= index < 12 else index - 6 if 12 <= index < 18 else 3
        return dict(
            **super().controls(),
            rate_control=(previous.TWO, self.rules()[self.constant]),
            other_side=(previous.TWO, self.rules()[alt]),
        )


def study(seeds):
    return previous.study(seeds, Selective())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
