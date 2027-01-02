"""Sequential inspection decisions using only the signed survey and purchased witnesses."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import rtm_duration_recall as dr
import torch

from rtm_model.revision_evidence import digest

POLICIES = ("gain", "uncertainty", "first", "second", "all", "none")


def streams(first, weights):
    path = Path(f"research/results/rtm-autoresearch-{first}-decoder-evidence.json.gz")
    archive = dr.fresh.read(path)
    assert digest(archive["sealed"]) == archive["seal"]
    for run in (first, first + 1):
        dr.trial.select_fixture(run)
        data = archive["sealed"]["data"]
        scopes = data["groups"][str(run)]
        entries = list(dr.one.verified_inputs(scopes, weights))
        for i, scope in enumerate(scopes):
            batch = entries[64 * i : 64 * (i + 1)]
            history = batch[0][2]
            prior = weights.posterior(history[:1])[0]
            survey, points, results = [], [], []
            meta = scope["meta"]
            for row, entry in zip(scope["rows"], batch, strict=True):
                gate, route, target, states = entry[-1]
                instance, nonce, _ = dr.one.identities(scope["split"], meta["name"], row["episode"])
                g, r, before = dr.trial.verified_pair(
                    row["survey"], meta, instance, nonce, dr.trial.fixture.after, target
                )
                assert (gate, route) == (g, r)
                probe = dr.one.pick(before, route, target, instance)
                survey.append((gate, route, target, before))
                ordered = [k for k in range(4) if k != target]
                points.append(1 + ordered.index(probe))
                known, seen = states[route]
                assert known == (before[route][0] | (1 << probe))
                results.append((seen >> probe) & 1)
            joint, _ = dr.trust.observations(weights, survey)
            labels = torch.tensor(
                [
                    dr.trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"])
                    for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True)
                ]
            )
            offset = 1024 * (run - first) + 64 * i
            reference = [case["direct"].get("independent") for case in data["cases"][offset : offset + 64]]
            yield run, (weights.prior, prior, joint, points), results, labels, reference


def play(public, outcomes, policy, thresholds, *, random_first=None, memories=None, costs=None):
    prior, first, joint, points = public
    forward = dr.stream(first, prior, 4, 1 / 32, 1 / 4, 0.25, waiting_phases=1)
    state, _ = next(forward)
    scores = defaultdict(list)
    choices, forecasts = [], []
    masks = torch.arange(16)
    for i, point in enumerate(points):
        table = joint[i]
        one = (masks & (1 << point)) != 0
        mass = state @ table
        mass = mass / mass.sum()
        marginal = mass[1::2].sum()
        p, other = mass[one].sum(), mass[~one].sum()
        prob1 = mass[one][1::2].sum() / p if p > 0 else marginal
        prob0 = mass[~one][1::2].sum() / other if other > 0 else marginal
        assert abs(float(marginal - p * prob1 - (1 - p) * prob0)) < 1e-12
        scores["gain"].append(float(p * (1 - p) * (prob1 - prob0) ** 2))
        scores["uncertainty"].append(float(marginal * (1 - marginal)))
        if costs is not None:
            n, k = len(points) - i, 32 - sum(choices)
            assert 0 <= k <= n
            selected = k == n or (k > 0 and scores[policy][-1] >= costs[n, k])
        elif policy in ("all", "none"):
            selected = policy == "all"
        elif i % 2 == 1:
            selected = not choices[-1]
        elif policy == "hash":
            selected = random_first[i // 2]
        elif policy in ("first", "second"):
            selected = policy == "first"
        else:
            selected = scores[policy][-1] >= thresholds[policy]
        choices.append(selected)
        if selected:
            result = outcomes[i]
            assert result in (0, 1)
            forecast = prob1 if result else prob0
            evidence = table[:, one if result else ~one].sum(1)
        else:
            forecast = marginal
            evidence = table.sum(1)
        if memories is not None:
            posterior = mass
            if selected:
                posterior = mass * (one if result else ~one)
                posterior = posterior / posterior.sum()
            torch.testing.assert_close(posterior[1::2].sum(), forecast, rtol=0, atol=1e-12)
            memories.append(posterior.tolist())
        state, _ = forward.send(evidence)
        forecasts.append(float(forecast))
    assert sum(choices) == {"all": 64, "none": 0}.get(policy, 32)
    return torch.tensor(forecasts, dtype=torch.float64), choices, scores


def main():
    torch.set_num_threads(1)
    weights = dr.RevisionWeights.load(dr.plan.WEIGHTS)
    scores = defaultdict(list)
    for pair in (711, 713):
        for _, public, outcomes, _, _ in streams(pair, weights):
            for key, values in play(public, outcomes, "all", {})[-1].items():
                scores[key].extend(values)
    thresholds = {key: median(values) for key, values in scores.items()}
    reports = {}
    for pair in (718, 720):
        for run, public, outcomes, labels, reference in streams(pair, weights):
            report = reports.setdefault(str(run), defaultdict(list))
            for policy in POLICIES:
                result, selected, _ = play(public, outcomes, policy, thresholds)
                if policy == "all":
                    torch.testing.assert_close(
                        result, torch.tensor(reference, dtype=torch.float64), rtol=0, atol=1e-12
                    )
                else:
                    purchased = {i: outcomes[i] for i, use in enumerate(selected) if use}
                    replay, again, _ = play(public, purchased, policy, thresholds)
                    assert again == selected and torch.equal(replay, result)
                report[policy].append(float((result - labels).square().mean()))
    losses = {run: {k: sum(v) / len(v) for k, v in report.items()} for run, report in reports.items()}
    summary = {k: sum(v[k] for v in losses.values()) / len(losses) for k in POLICIES}
    passed = all(
        summary[k] - summary["gain"] >= 0.002 and min(v[k] - v["gain"] for v in losses.values()) >= -0.0005
        for k in ("first", "second", "uncertainty")
    )
    dr.print_report(
        {
            "run": 725,
            "developmentCases": 4096,
            "cases": 4096,
            "thresholds": thresholds,
            "scores": losses,
            "meanLoss": summary,
            "replayPass": passed,
        }
    )


if __name__ == "__main__":
    main()
