"""Paired provenance trial with common history-blind intervention times."""

import rtm_reliability_trial as rel
import torch

from rtm_model.revision_evidence import digest

trial, b = rel.trial, rel.b
POLICIES = ("given", "ignore", "fixed", "half", "high")
ARMS = ("gain",) + tuple(prefix + key for prefix in ("original_", "swapped_") for key in POLICIES)


def histories(weights, scope, calls):
    meta, split, group = scope["meta"], scope["split"], scope["group"]
    if calls:
        name = meta["name"]
        episode = group * trial.paired.PER_SCOPE + 1
        call = calls[meta["source"]]
        phases = {
            epoch: trial.request_packets(
                call, name, meta["plan"], episode, "pair-1", epoch, (range(4), range(4)), None
            )
            for epoch in ("before", "after")
        }
        scope["donor"] = {
            "event_id": "pair-1",
            "expected_revision": 3,
            "instance": digest([trial.domain(split), name, episode]),
            **phases,
        }
    records = trial.calibration_masks(meta, scope["events"] + [scope["donor"]], split, group)
    assert len(records) == 2
    return [weights.posterior([record])[0] for record in records]


def forecast(first, prior, rows, ledger):
    result = {}
    for name, level in (("given", 1.0), ("ignore", 0.0), ("half", 0.5), ("high", 0.9)):
        start = torch.lerp(prior, first, level) if level != 1 else first
        trace = rel.learn.restore.replay_fixed((start, prior, rows), ledger, rel.learn.FIXED)
        result[name] = rel.learn.restore.forecast(trace)
        if name == "half":
            memory = trace[:, :16].tolist()
    result["fixed"] = (result["given"] + result["ignore"]) / 2
    return result, memory


def derive(weights, scopes, calls=None):
    priors = {}
    for (split, g), scope in zip(((s, g) for s in trial.SPLITS for g in range(8)), scopes, strict=True):
        assert (scope["split"], scope["group"]) == (split, g)
        assert scope["meta"] == b.one.active.manifest(weights, split, g)
        priors[split, g] = histories(weights, scope, calls)
    cases = []
    for scope in scopes:
        meta, split, g = scope["meta"], scope["split"], scope["group"]
        source, inputs, _ = rel.checks.causes.primary(
            weights, scope, calls[meta["source"]] if calls else None, blind=True
        )
        assert torch.equal(inputs[0], weights.prior)
        assert set(source.visible) == {i for i, row in enumerate(scope["rows"]) if "current" in row["query"]}
        selected = rel.schedule(inputs)
        ledger = {i: rel.checks.read(source, i, "degraded") for i in selected}
        assert set(ledger) == {i for i, row in enumerate(scope["rows"]) if "degraded" in row}
        assert all("confirm" not in row and "repeat" not in row for row in scope["rows"])
        choose = int(digest([trial.fixture.run, g, "swap"]), 16) % 2
        swapped = trial.SPLITS.index(split) == choose
        results = {}
        for prefix, first in (("original_", priors[split, g][0]), ("swapped_", priors[split, (g + 3) % 8][1])):
            values, masses = forecast(first, weights.prior, inputs[2], ledger)
            results.update({prefix + k: v for k, v in values.items()})
            if swapped == (prefix == "swapped_"):
                memory = masses
                results["gain"] = values["half"]
        assert torch.equal(results["original_ignore"], results["swapped_ignore"])
        for i, (_, route, target, _) in enumerate(source.surveys):
            cases.append(
                {
                    "attempt": source.requests[i][1],
                    "ctx": 2 * route + target % 2,
                    "novel": trial.experiment.PANELS[g].startswith("novel/"),
                    "memory": memory[i],
                    "inspected": i in source.visible,
                    "selected": i in ledger,
                    "swapped": swapped,
                    "direct": {key: float(values[i]) for key, values in results.items()},
                }
            )
    assert len(cases) == 1024 and sum(c["swapped"] for c in cases) == 512
    return cases


def compare(data, losses, novel, runs):
    cases = data["cases"]
    assert sum(c["selected"] for c in cases) == 256 and sum(c["inspected"] for c in cases) == 1024
    paired = {k: (losses["original_" + k] + losses["swapped_" + k]) / 2 for k in POLICIES}
    scores = {k: b.pooled(paired[k] - paired["half"], novel) for k in POLICIES if k != "half"}
    safe = {
        p + k: b.pooled(losses[p + k] - losses[p + "high"], novel)
        for p in ("original_", "swapped_")
        for k in ("given", "ignore")
    }
    high = safe["swapped_given"]
    return {
        "pairedBrier": {k: float(v.mean()) for k, v in paired.items()},
        "policy": scores,
        "policyPass": all(scores[k]["pass"] and min(scores[k]["perRun"]) >= 0 for k in ("given", "ignore", "fixed")),
        "high": safe,
        "highPass": high["pass"] and min(high["perRun"]) >= 0 and min(safe["original_given"]["perRun"]) >= -0.0005,
        "firstInspections": 1024,
        "confirmations": 256,
    }
