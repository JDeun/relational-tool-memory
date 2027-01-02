"""Prospective transient and stationary policy comparison with one joint seal."""

import argparse
from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_adaptive_recall as adaptive
import rtm_cross_backbone_evaluation as cross
import rtm_duration_recall as duration
import rtm_experience_trial as stream
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_partial_transfer as partial
import rtm_product_revision_prospective as trial
import rtm_retained_relation as retain
import rtm_temporary_shift as replay
import torch
from rtm_internal_readout import print_report, sha256_file

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

RUNS = (696, 697)
CANDIDATE = "retain32-8"
DURATION = (711, 712, 713, 714)
PARTIAL = (718, 719, 720, 721)
STATE_TRIALS = (*DURATION, *PARTIAL)


def derive(scopes, weights):
    cases = []
    entries = list(one.verified_inputs(scopes, weights))
    for batch in cross.chunks(entries, 64):
        history = batch[0][2]
        inputs = [row[-1] for row in batch]
        modes, change = retain.predict(weights, history, inputs, ((32, 8),))
        modes["recall32"] = replay.predict(weights, history, inputs)["recall32"]
        selected = CANDIDATE
        if trial.fixture.run in (705, 706, *STATE_TRIALS):
            selected = "adaptive"
            direct, ratios = adaptive.predict(weights, history, inputs)
            modes[selected] = torch.lerp(modes["online"], modes[CANDIDATE], ratios.sigmoid()[:, None])
            modes["fixedHalf"] = (modes["online"] + modes[CANDIDATE]) / 2
            torch.testing.assert_close(modes[selected][:, 1::2].sum(-1), direct["mix1"], rtol=0, atol=1e-12)
        if trial.fixture.run in DURATION:
            selected = "duration"
            modes[selected], active = duration.predict(weights, history, inputs, chance=0.25)
            previous = change[0] * ratios.sigmoid()
        if trial.fixture.run in PARTIAL:
            selected = "partial"
            joint, logs = duration.trust.observations(weights, inputs)
            first = weights.posterior(history[:1])[0]
            for key, (states, prob) in partial.policies(weights.prior, first, logs):
                if key == "original":
                    torch.testing.assert_close(prob, change[0] * ratios.sigmoid(), rtol=0, atol=1e-12)
                    continue
                modes[key] = duration.trust.forecasts(joint, states[None])[0]
                if key == "independent":
                    previous = prob
                if key == selected:
                    active = prob
        for i, (meta, group, _, query, (_, route, target, _)) in enumerate(batch):
            cases.append(
                {
                    "attempt": query["attempt"],
                    "scope": meta["name"],
                    "ctx": 2 * route + target % 2,
                    "novel": trial.experiment.PANELS[group].startswith("novel/"),
                    "changeProbability": float(change[0, i]),
                    **(
                        {"active": float(active[i]), "previousActive": float(previous[i])}
                        if selected in ("duration", "partial")
                        else {}
                    ),
                    "memory": modes[selected][i].tolist(),
                    "direct": {name: float(values[i, 1::2].sum()) for name, values in modes.items()},
                }
            )
    assert len(cases) == len({case["attempt"] for case in cases}) == 1024
    return cases


def prepare(weights, runs=RUNS):
    data = {"groups": {}, "cases": []}
    for run in runs:
        trial.select_fixture(run)
        scopes = one.collect_scopes(weights)
        data["groups"][str(run)] = scopes
        data["cases"].extend(derive(scopes, weights))
    return data


def verified(sealed, weights):
    data, proof = sealed["data"], sealed["proof"]
    assert set(data["groups"]) == set(map(str, RUNS))
    computed = []
    for run in RUNS:
        trial.select_fixture(run)
        computed.extend(derive(data["groups"][str(run)], weights))
    for row, expected in zip(data["cases"], computed, strict=True):
        for key in ("memory", "changeProbability"):
            np.testing.assert_allclose(row[key], expected[key], rtol=1e-12, atol=1e-12)
        assert row["direct"].keys() == expected["direct"].keys()
        assert all(abs(row["direct"][k] - value) < 1e-12 for k, value in expected["direct"].items())
        assert row | {k: expected[k] for k in ("memory", "changeProbability", "direct")} == expected
    cases = data["cases"]
    forecasts = {name: [case["direct"][name] for case in cases] for name in cases[0]["direct"]}
    rows = stream.inputs(cases)
    assert proof["model"] == "qwen-2b" and proof["bridge"] == fresh.BRIDGES[674]["qwen-2b"][1]
    assert proof["inputs"] == digest(rows)
    for arm in ("on", "off"):
        probabilities = proof["predictions"][arm]
        assert len(probabilities) == len(proof[arm]) == len(cases) == 2048
        assert all(0 <= v <= 1 for v in probabilities)
        expected = cross.probabilities(rows, proof[arm], proof["calibration"])
        np.testing.assert_allclose(expected, probabilities, rtol=0, atol=1e-12)
        forecasts[arm] = probabilities
    return forecasts


def outcomes(sealed, seal, runs=RUNS):
    observed = {}
    for run in runs:
        trial.select_fixture(run)
        observed.update(trial.outcomes_for(sealed["data"]["groups"][str(run)], seal))
    assert len(observed) == 32
    return observed


def score(run, scopes, cases, packets, seal, forecasts):
    trial.select_fixture(run)
    labels, positions = [], []
    for scope in scopes:
        meta = scope["meta"]
        start, end, _ = trial.excursion(trial.domain(scope["split"]), scope["group"])
        for i, (row, packet) in enumerate(zip(scope["rows"], packets[meta["name"]], strict=True)):
            labels.append(trial.verified_outcome(meta, row, packet, seal, scope["split"]))
            positions.append(0 if i < start else 1 if i < end else 2)
    assert len(labels) == len(cases) == 1024
    novel = np.array([case["novel"] for case in cases])
    losses = {arm: (np.asarray(values) - labels) ** 2 for arm, values in forecasts.items()}
    parts = (
        {key: np.asarray(positions) == i for i, key in enumerate(("before", "during", "return"))}
        if run in (696, 701, 705, 711, 713, 718, 720)
        else {}
    )
    comparisons = {}
    candidate = "adaptive" if "adaptive" in forecasts else CANDIDATE
    arms = {CANDIDATE: ("online", "recall32"), "on": (candidate, "off")}
    if candidate == "adaptive":
        arms[candidate] = ("online", CANDIDATE, "fixedHalf", "recall32")
    if "duration" in forecasts:
        arms["duration"] = ("online", "adaptive", CANDIDATE, "fixedHalf")
        arms["on"] = ("duration", "off", "adaptive")
    if "partial" in forecasts:
        arms["partial"] = ("independent", "parent", "different", "adaptive", "online")
        arms["on"] = ("partial", "off", "independent")
    for arm, controls in arms.items():
        comparisons[arm] = {}
        for control in controls:
            delta = losses[control] - losses[arm]
            comparisons[arm][control] = one.comparison(delta, novel) | {
                "sectionGains": {name: float(delta[mask].mean()) for name, mask in parts.items()}
            }
    change = np.asarray([case.get("active", case["changeProbability"]) for case in cases])
    return {
        "cases": len(cases),
        "brier": {key: float(row.mean()) for key, row in losses.items()},
        "comparisons": comparisons,
        "meanChangeProbability": float(change.mean()),
        "sections": {
            k: {
                "cases": int(mask.sum()),
                "meanChangeProbability": float(change[mask].mean()),
                "brier": {name: float(values[mask].mean()) for name, values in losses.items()},
            }
            for k, mask in parts.items()
        },
    }


def audit(archive, weights):
    sealed, seal = archive["sealed"], archive["seal"]
    assert digest(sealed) == seal
    forecasts = verified(sealed, weights)
    assert len(archive["outcomes"]) == 32
    reports = {}
    for index, run in enumerate(RUNS):
        chunk = slice(1024 * index, 1024 * (index + 1))
        reports[str(run)] = score(
            run,
            sealed["data"]["groups"][str(run)],
            sealed["data"]["cases"][chunk],
            archive["outcomes"],
            seal,
            {key: values[chunk] for key, values in forecasts.items()},
        )
    change = reports["696"]["comparisons"][CANDIDATE]["online"]
    stable = reports["697"]["comparisons"][CANDIDATE]["online"]
    retained = (
        change["pass"]
        and min(change["sectionGains"][k] for k in ("during", "return")) >= 0
        and stable["gain"] >= -0.002
    )
    ordinary = sealed["proof"]["ordinary"]
    preserved = sum(v["cases"] for v in ordinary.values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary.values()
    )
    internal = all(c["pass"] for report in reports.values() for c in report["comparisons"]["on"].values())
    return {
        "runs": list(RUNS),
        "seal": seal,
        "retentionPass": retained,
        "internalPass": internal and preserved,
        "ordinary": ordinary,
        "ordinaryPreserved": preserved,
        "conditions": reports,
        "releaseEligible": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "seal", "outcomes", "audit"))
    for arg in ("data", "proof", "output"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--published")
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = RevisionWeights.load(plan.WEIGHTS)
    if args.phase == "prepare":
        fresh.write(args.output, prepare(weights))
    elif args.phase == "seal":
        sealed = {
            "data": fresh.read(args.data),
            "proof": fresh.read(args.proof),
            "weights": weights.digest,
            "evaluator": sha256_file(Path(__file__)),
        }
        forecasts = verified(sealed, weights)
        seal = digest(sealed)
        fresh.write(args.output, {"sealed": sealed, "seal": seal})
        print_report(
            {
                "runs": list(RUNS),
                "commitment": seal,
                "forecasts": digest(forecasts),
                "archive": sha256_file(args.output),
                "cases": len(sealed["data"]["cases"]),
            }
        )
    elif args.phase == "outcomes":
        archive = fresh.read(args.data)
        assert digest(archive["sealed"]) == archive["seal"] == args.published
        verified(archive["sealed"], weights)
        fresh.write(args.output, archive | {"outcomes": outcomes(archive["sealed"], archive["seal"])})
    else:
        print_report(audit(fresh.read(args.data), weights))


if __name__ == "__main__":
    main()
