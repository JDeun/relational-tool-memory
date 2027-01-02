"""Run a bounded on-CPU comparison. All grading lives in a second module."""

import hashlib
import json
import sys

import torch
from rtm_csv_circle import INPUTS, RULES, World, extract, history
from rtm_csv_net import direct, external, joint, remove, statistics, train, weights
from rtm_csv_plan import act, fixed_plan, make_plan

SEEDS = (505201001, 505201002)


def fingerprint(tensor):
    return hashlib.sha256(
        tensor.contiguous().numpy().astype("<f8").tobytes()
    ).hexdigest()


def choose(records, net, small, parameters, separate):
    evidence = statistics(records)
    state = net.encode(evidence)
    clean = joint(net.decode(state))
    using = make_plan(clean, 3)
    where = using["probes"]
    reduced = remove(evidence)
    exact = direct(records)
    computed = external(records, parameters)
    probability_error = max(
        abs(a - b)
        for x, y in zip(clean, computed, strict=True)
        for a, b in zip(x, y, strict=True)
    )
    plans = {
        "memory": using,
        "separate": make_plan(joint(separate(evidence)), 3),
        "limited": make_plan(joint(net(reduced)), 3),
        "retrained": make_plan(joint(small(reduced)), 3),
        "external": make_plan(computed, 3),
        "fixed": fixed_plan(clean, [0, 1, 2]),
        "misbound": make_plan(joint(net.decode(state.flip(1))), 3),
        **{f"lookup{b}": make_plan(exact, b) for b in range(4)},
    }
    # A contradictory A-column is a *possible* earlier report. It contains no test label.
    alternative = tuple((*r[:4], 1 - r[4], r[5]) for r in records)
    donor = net.encode(statistics(alternative))
    assert torch.equal(donor[1], state[1])
    journal = [fingerprint(state)]
    for key, source in (
        ("exchanged", alternative),
        ("corrected", records),
        ("withdrawn", alternative),
        ("reapplied", records),
    ):
        if key == "exchanged":
            state[0] = donor[0]
        else:
            state = net.encode(statistics(source))
        journal.append(fingerprint(state))
        plans[key] = fixed_plan(joint(net.decode(state)), where)
    assert journal[0] == journal[2] == journal[4] and journal[1] == journal[3]
    return {
        "history": records,
        "journal": journal,
        "plans": plans,
        "probability_error": probability_error,
    }


def execute(world, plan):
    guess = act(plan, world.check)
    values = extract(world.queries, guess)
    return [world.calls, guess, values]


def evaluate(rule, net, small, parameters, separate):
    trial = choose(history(rule), net, small, parameters, separate)
    trial["runs"] = {
        k: [execute(World(rule, x), plan) for x in INPUTS]
        for k, plan in trial["plans"].items()
    }
    return trial


def main(i):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = SEEDS[i]
    net, loss = train(seed, False)
    small, control = train(seed, True)
    separate, alt = train(seed, False, coupled=False)
    prior = weights(separate)
    params = weights(net)
    w = weights(small)
    with torch.no_grad():
        trials = [evaluate(rule, net, small, params, separate) for rule in RULES]
    assert params == weights(net) and w == weights(small) and prior == weights(separate)
    print(
        json.dumps(
            {
                "seed": seed,
                "params": params,
                "retrained": w,
                "separate": prior,
                "alternative": alt,
                "loss": loss,
                "control": control,
                "trials": trials,
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
