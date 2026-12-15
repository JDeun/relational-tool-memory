"""Compare the surveillance value of real outcomes under a matched call budget."""

import json

import numpy as np

import rtm_paired_route_acquisition as trial
from rtm_probe_change_monitor import first_crossing, wilson

RUN, SEED, TRIALS = 564, 56401, 65_536
TOTAL_CALLS, DEADLINE_CALLS, STRIDE_CALLS = 896, 336, 112
SHIFTS = (224, 448)
PROTOCOLS = {
    "base": (0, 2),
    "extraReference": (0, 2, 3),
    "extraIntervention": (0, 1, 2),
    "all": (0, 1, 2, 3),
}


def marginal(policy, positions):
    cells = [0.] * (1 << len(positions))
    for mask, weight in enumerate(policy):
        index = sum(trial.third.bit(mask, point) << index for index, point in enumerate(positions))
        cells[index] += weight
    assert sum(cells) == 1.
    return np.array(cells)


def observations(random, probabilities):
    return np.searchsorted(probabilities.cumsum(), random, side="right")


def evaluate(positions, rng):
    call_price = 5 + len(positions)
    horizon, deadline, stride = (value // call_price for value in (TOTAL_CALLS, DEADLINE_CALLS, STRIDE_CALLS))
    # Before spending a reference, early screening only keeps scopes whose two contrasts differ.
    # The favored intervention is first in the list after applying the observed axis order.
    laws = {
        key: marginal(trial.law((0, 1, 0), reliability, key != "uninformative"), positions)
        for key, reliability in zip(trial.PANELS, trial.RELIABILITY, strict=True)
    }
    weak = laws["drift"]
    absent = laws["uninformative"]
    increments = np.log(absent / weak)
    expectation = {key: float(p @ (absent / weak)) for key, p in laws.items() if key != "uninformative"}
    assert all(value <= 1 + 1e-12 for value in expectation.values())
    uniforms = rng.random((TRIALS, horizon))
    stable = {}
    for panel in expectation:
        signals = increments[observations(uniforms, laws[panel])]
        alarms = first_crossing(signals, stride)["mixture"]
        count = int(np.count_nonzero(alarms <= horizon))
        stable[panel] = {"alarms": count, "rate": count / TRIALS, "interval": wilson(count, TRIALS)}
    shifts = {}
    for call_budget in SHIFTS:
        index = call_budget // call_price
        signals = np.concatenate((increments[observations(uniforms[:, :index], weak)],
                                  increments[observations(uniforms[:, index:], absent)]), axis=1)
        alarms = first_crossing(signals, stride)["mixture"]
        live = alarms > index
        total = int(np.count_nonzero(live))
        by_deadline = int(np.count_nonzero(live & (alarms <= index + deadline)))
        shifts[call_budget] = {"samplesBeforeShift": index, "eligibleAtShift": total, "detected": by_deadline,
                               "rate": by_deadline / total, "interval": wilson(by_deadline, total)}
    return {"expectedCallsPerSample": call_price, "referenceHorizon": horizon, "referenceDeadline": deadline,
            "stride": stride, "likelihoodExpectation": expectation,
            "klChangeToStablePerCall": float(absent @ increments / call_price),
            "stable": stable, "shifts": shifts,
            "passes": all(metrics["rate"] <= .01 for metrics in stable.values()) and
            all(metrics["rate"] >= .80 for metrics in shifts.values())}


def main():
    outcomes = {name: evaluate(positions, np.random.default_rng(SEED)) for name, positions in PROTOCOLS.items()}
    print(json.dumps({"run": RUN, "seed": SEED, "trialsPerPanel": TRIALS, "callHorizon": TOTAL_CALLS,
                      "callDeadline": DEADLINE_CALLS, "protocols": outcomes}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
