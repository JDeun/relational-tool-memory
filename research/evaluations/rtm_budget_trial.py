"""Prospective selective inspections. Policies never see witnesses they did not buy."""

import argparse
from pathlib import Path

import numpy as np
import rtm_decoder_trial as decoder
import rtm_fresh_backbone_trial as fresh
import rtm_one_pair_trial as one
import rtm_probe_budget as budget
import rtm_product_revision_prospective as trial
import torch

from rtm_model.revision_evidence import digest

RUNS = (726, 727)
THRESHOLDS = {"gain": 0.008734794452524444, "uncertainty": 0.22322850045596232}
ARMS = ("gain", "uncertainty", "hash")


class Inspections:
    def __init__(self, scope, call):
        self.scope = scope
        self.meta = scope["meta"]
        self.call = call
        self.requests, self.visible = {}, {}
        self.surveys = []
        for i, row in enumerate(scope["rows"]):
            target = row["target"]
            name = self.meta["name"]
            episode = row["episode"]
            assert episode == trial.experiment.CALIBRATION_CASES + 64 * scope["group"] + i
            instance, nonce, attempt = one.identities(scope["split"], name, episode)
            assert row["query"]["attempt"] == attempt
            gate, route, before = trial.verified_pair(
                row["survey"], self.meta, instance, nonce, trial.fixture.after, target
            )
            assert gate & (1 << target)
            point = one.pick(before, route, target, instance)
            self.requests[i] = instance, attempt, point
            self.surveys.append((gate, route, target, before))
        assert len(self.requests) == 64

    def __getitem__(self, i):
        row = self.scope["rows"][i]
        instance, attempt, point = self.requests[i]
        gate, route, target, before = self.surveys[i]
        if self.call is not None and "current" not in row["query"]:
            profiles = [[point] if lane == route else [] for lane in range(2)]
            row["query"]["current"] = trial.request_packets(
                self.call, self.meta["name"], self.meta["plan"], row["episode"], attempt, "current", profiles, target
            )
        packets = row["query"]["current"]
        g, r, states = trial.verified_pair(packets, self.meta, instance, attempt, trial.fixture.after, target)
        known, seen = states[r]
        assert (g, r) == (gate, route) and states[1 - r] == (0, 0) and known == 1 << point
        if known & before[r][0]:
            assert seen == before[r][1] & known
        self.visible[i] = seen >> point
        return self.visible[i]


def derive(weights, scopes, calls=None):
    cases = []
    for (split, group), scope in zip(((s, g) for s in trial.SPLITS for g in range(8)), scopes, strict=True):
        meta = scope["meta"]
        assert (split, group) == (scope["split"], scope["group"]) and meta == one.active.manifest(
            weights, split, group
        )
        history = trial.calibration_masks(meta, scope["events"], split, group)
        assert len(history) == 1
        source = Inspections(scope, calls[meta["source"]] if calls else None)
        joint, _ = budget.dr.trust.observations(weights, source.surveys)
        points = []
        for i, (_, _, target, _) in enumerate(source.surveys):
            points.append(1 + [x for x in range(4) if x != target].index(source.requests[i][2]))
        public = (weights.prior, weights.posterior(history)[0], joint, points)
        coins = [int(digest([source.requests[i][0], "half"]), 16) % 2 == 0 for i in range(0, 64, 2)]
        results = {}
        used = set()
        memories = []
        for key in ARMS:
            source.visible = {}
            pred, choices, _ = budget.play(
                public, source, key, THRESHOLDS, random_first=coins, memories=memories if key == "gain" else None
            )
            assert set(source.visible) == {i for i, use in enumerate(choices) if use} and len(source.visible) == 32
            check, again, _ = budget.play(public, dict(source.visible), key, THRESHOLDS, random_first=coins)
            assert again == choices and torch.equal(pred, check)
            used.update(source.visible)
            results[key] = (pred, choices)
        assert used == {i for i, row in enumerate(scope["rows"]) if "current" in row["query"]}
        for i, (_, route, target, _) in enumerate(source.surveys):
            cases.append(
                {
                    "attempt": source.requests[i][1],
                    "ctx": 2 * route + target % 2,
                    "novel": trial.experiment.PANELS[group].startswith("novel/"),
                    "memory": memories[i],
                    "selected": {k: v[1][i] for k, v in results.items()},
                    "direct": {k: float(v[0][i]) for k, v in results.items()},
                }
            )
    assert len(cases) == 1024
    return cases


def prepare(weights):
    data = {"groups": {}, "cases": []}
    for run in RUNS:
        trial.select_fixture(run)
        scopes = one.collect_scopes(weights, survey_only=True)
        with trial.witnesses() as calls:
            data["cases"].extend(derive(weights, scopes, calls))
        data["groups"][str(run)] = scopes
    return data


def verify(sealed, weights):
    data, proof = sealed["data"], sealed["proof"]
    assert sealed["thresholds"] == THRESHOLDS
    assert sealed["weights"] == weights.digest and set(data["groups"]) == set(map(str, RUNS))
    expected = []
    for run in RUNS:
        trial.select_fixture(run)
        expected.extend(derive(weights, data["groups"][str(run)]))
    cases = data["cases"]
    assert len({row["attempt"] for row in cases}) == 2048
    for row, calculated in zip(cases, expected, strict=True):
        np.testing.assert_allclose(row["memory"], calculated["memory"], rtol=0, atol=1e-12)
        assert set(row["direct"]) == set(ARMS)
        assert all(abs(row["direct"][k] - calculated["direct"][k]) < 1e-12 for k in ARMS)
        assert row | {"memory": calculated["memory"], "direct": calculated["direct"]} == calculated
    rows = decoder.stream.inputs(cases)
    assert proof["inputs"] == digest(rows) and proof["model"] == "olmo-1b"
    assert proof["bridge"] == fresh.BRIDGES[674]["olmo-1b"][1]
    np.testing.assert_allclose(proof["on"], decoder.decode(rows, proof), rtol=0, atol=1e-10)
    old = decoder.cross.probabilities(rows, proof["logits"], proof["coeff"])
    np.testing.assert_allclose(proof["old"], old, rtol=0, atol=1e-10)
    ctx = torch.tensor([case["ctx"] for case in cases])
    off = decoder.decoder.apply(torch.zeros(2048, 16, dtype=torch.float64), ctx, decoder.load_file(decoder.DECODER))
    np.testing.assert_allclose(proof["offMatched"], off, rtol=0, atol=1e-10)
    return {k: [c["direct"][k] for c in cases] for k in ARMS} | {k: proof[k] for k in ("on", "old", "offMatched")}


def pooled(delta, novel):
    blocks = delta.reshape(2, 2, 8, 64).mean(-1)
    draw = np.random.default_rng(72601).integers(0, 2, (10000, 2, 2, 8))
    samples = blocks[np.arange(2)[None, :, None, None], draw, np.arange(8)].mean((1, 2, 3))
    low, high = np.quantile(samples, [0.025, 0.975]).tolist()
    gains = delta.reshape(2, 1024).mean(1).tolist()
    return {
        "gain": float(delta.mean()),
        "interval": [low, high],
        "perRun": gains,
        "novel": float(delta[novel].mean()),
        "pass": bool(delta.mean() >= 0.002 and low > 0 and min(gains) >= -0.0005 and delta[novel].mean() >= 0),
    }


def audit(archive, weights):
    sealed, seal = archive["sealed"], archive["seal"]
    assert digest(sealed) == seal
    predictions = verify(sealed, weights)
    data = sealed["data"]
    cases = data["cases"]
    novel = np.array([row["novel"] for row in cases])
    labels = []
    assert len(archive["outcomes"]) == 32
    for run in RUNS:
        trial.select_fixture(run)
        for scope in data["groups"][str(run)]:
            meta = scope["meta"]
            for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True):
                assert row["query"]["attempt"] == cases[len(labels)]["attempt"]
                labels.append(trial.verified_outcome(meta, row, packet, seal, scope["split"]))
    losses = {k: (np.asarray(values) - labels) ** 2 for k, values in predictions.items()}
    policy = {k: pooled(losses[k] - losses["gain"], novel) for k in ("hash", "uncertainty")}
    internal = {}
    for i, run in enumerate(RUNS):
        block = slice(1024 * i, 1024 * (i + 1))
        internal[str(run)] = {
            k: one.comparison((losses[k] - losses["on"])[block], novel[block]) for k in ("gain", "old", "offMatched")
        }
    ordinary = sealed["proof"]["ordinary"]
    preserved = sum(v["cases"] for v in ordinary.values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary.values()
    )
    counts = {k: sum(row["selected"][k] for row in cases) for k in ARMS}
    assert set(counts.values()) == {1024}
    return {
        "runs": list(RUNS),
        "seal": seal,
        "cases": len(cases),
        "selected": counts,
        "uniqueProbes": sum(any(row["selected"].values()) for row in cases),
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "policy": policy,
        "internal": internal,
        "ordinaryPreserved": preserved,
        "ordinary": ordinary,
        "policyPass": all(row["pass"] for row in policy.values()),
        "internalPass": preserved and all(row[k]["pass"] for row in internal.values() for k in ("gain", "offMatched")),
        "releaseEligible": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "seal", "outcomes", "audit"))
    for name in ("data", "proof", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--published")
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = decoder.RevisionWeights.load(decoder.plan.WEIGHTS)
    if args.phase == "prepare":
        fresh.write(args.output, prepare(weights))
    elif args.phase == "seal":
        proof = fresh.read(args.proof)
        data = fresh.read(args.data)
        ctx = torch.tensor([case["ctx"] for case in data["cases"]])
        proof["offMatched"] = decoder.decoder.apply(
            torch.zeros(2048, 16, dtype=torch.float64), ctx, decoder.load_file(decoder.DECODER)
        ).tolist()
        sealed = {
            "data": data,
            "proof": proof,
            "weights": weights.digest,
            "source": decoder.sha256_file(Path(__file__)),
            "selector": decoder.sha256_file(Path(budget.__file__)),
            "thresholds": THRESHOLDS,
        }
        forecasts = verify(sealed, weights)
        seal = digest(sealed)
        fresh.write(args.output, {"sealed": sealed, "seal": seal})
        decoder.print_report(
            {
                "runs": list(RUNS),
                "commitment": seal,
                "forecasts": digest(forecasts),
                "cases": len(data["cases"]),
                "archive": decoder.sha256_file(args.output),
            }
        )
    elif args.phase == "outcomes":
        archive = fresh.read(args.data)
        assert digest(archive["sealed"]) == archive["seal"] == args.published
        verify(archive["sealed"], weights)
        fresh.write(
            args.output, archive | {"outcomes": decoder.excursion.outcomes(archive["sealed"], archive["seal"], RUNS)}
        )
    else:
        decoder.print_report(audit(fresh.read(args.data), weights))


if __name__ == "__main__":
    main()
