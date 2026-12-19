"""Recheck a non-target profile on the executing path under a fixed budget."""

from functools import cache
from pathlib import Path

import numpy as np
import rtm_competing_causes as causes
import rtm_product_revision_prospective as trial

from rtm_model.revision_evidence import digest

budget = causes.budget
ARMS = ("gain", "random", "repeat", "none", "assumeChange")
COSTS = Path("research/results/rtm-autoresearch-735-confirmation-costs.json.gz")
HASH = "1756b6fca3646b98eebb4d873469dc20cab0ebeb2b4740df80d73bbd68e70537"


@cache
def costs():
    assert budget.decoder.sha256_file(COSTS) == HASH
    return {(n, k): v for n, k, v in budget.fresh.read(COSTS)["costs"]}


def read(source, i, channel):
    assert i in source.visible and channel in ("repeat", "confirm", "degraded")
    meta = source.meta
    row = source.scope["rows"][i]
    instance, _, point = source.requests[i]
    gate, route, target, _ = source.surveys[i]
    nonce = digest([trial.domain(source.scope["split"]), meta["name"], row["episode"], "recheck", channel])
    if channel not in row and source.call is not None:
        profiles = [[point] if lane == route else [] for lane in range(2)]
        row[channel] = trial.request_packets(
            source.call, meta["name"], meta["plan"], row["episode"], nonce, channel, profiles, target
        )
    g, r, states = trial.verified_pair(row[channel], meta, instance, nonce, trial.fixture.after, target)
    assert (g, r) == (gate, route) and states[1 - route] == (0, 0) and states[route][0] == 1 << point
    return states[route][1] >> point


def derive(weights, scopes, calls=None):
    cases = []
    groups = ((split, g) for split in trial.SPLITS for g in range(8))
    for (split, g), scope in zip(groups, scopes, strict=True):
        meta = scope["meta"]
        assert meta == budget.one.active.manifest(weights, split, g)
        assert (scope["split"], scope["group"]) == (split, g)
        source, inputs, direct = causes.primary(weights, scope, calls[meta["source"]] if calls else None)
        selected = set(source.visible)
        assert selected == {i for i, row in enumerate(scope["rows"]) if "current" in row["query"]}

        def independent(i, source=source):
            return read(source, i, "confirm")

        candidate, used, _ = causes.replay(inputs, "select", lookup=independent, costs=costs())
        ranking = sorted(range(32), key=lambda n: digest([source.requests[0][0], "sample", n]))
        random, other, _ = causes.replay(inputs, "random", lookup=independent, random_set=set(ranking[:8]))
        # The repeat control consumes the same slots. Its predictor cannot see the schedule.
        for i in used:
            assert read(source, i, "repeat") == source.visible[i]
        none, _, _ = causes.replay(inputs)
        for channel, expected in (("confirm", used.keys() | other.keys()), ("repeat", set(used))):
            assert {i for i, row in enumerate(scope["rows"]) if channel in row} == expected
        for i, (_, route, target, _) in enumerate(source.surveys):
            memory, fault, changed = candidate[i]
            inactive = float(none[i][0][1::2].sum())
            cases.append(
                {
                    "attempt": source.requests[i][1],
                    "ctx": 2 * route + target % 2,
                    "novel": trial.experiment.PANELS[g].startswith("novel/"),
                    "memory": memory.tolist(),
                    "channelProbability": fault,
                    "changeProbability": changed,
                    "inspected": i in selected,
                    "selected": {
                        "gain": i in used,
                        "random": i in other,
                        "repeat": i in used,
                        "none": False,
                        "assumeChange": False,
                    },
                    "conflict": i in used and used[i] != source.visible[i],
                    "direct": {
                        "gain": float(memory[1::2].sum()),
                        "random": float(random[i][0][1::2].sum()),
                        "repeat": inactive,
                        "none": inactive,
                        "assumeChange": float(direct[i]),
                    },
                }
            )
    assert len(cases) == 1024
    return cases


def compare(data, losses, novel, runs):
    reports = {}
    for name in ("random", "repeat", "none", "assumeChange"):
        delta = losses[name] - losses["gain"]
        change = budget.one.comparison(delta[:1024], novel[:1024])
        stable = budget.one.comparison(delta[1024:], novel[1024:])
        reports[name] = {"change": change, "stable": stable, "pass": change["pass"] and stable["gain"] >= -0.0005}
    trial.select_fixture(runs[0])
    labels = []
    for scope in data["groups"][str(runs[0])]:
        group = scope["group"]
        start, stop, _ = trial.excursion(trial.domain(scope["split"]), group)
        kind = "fault" if trial.faulty_channel(scope["split"], group) else "change"
        labels.extend([kind if start <= i < stop else "unchanged" for i in range(64)])
    labels = np.asarray(labels + ["stable"] * 1024)
    rows = data["cases"]
    sections = {}
    for key in ("fault", "change", "unchanged", "stable"):
        mask = labels == key
        sections[key] = {
            "cases": int(mask.sum()),
            "brier": {k: float(v[mask].mean()) for k, v in losses.items()},
            **{
                k: float(np.asarray([row[k] for row in rows])[mask].mean())
                for k in ("channelProbability", "changeProbability")
            },
            "checks": int(sum(row["selected"]["gain"] for row, yes in zip(rows, mask, strict=True) if yes)),
            "conflicts": int(sum(row["conflict"] for row, yes in zip(rows, mask, strict=True) if yes)),
        }
        if key != "fault":
            assert sections[key]["conflicts"] == 0
    counts = {k: sum(c["selected"][k] for c in rows) for k in ARMS}
    assert counts == {"gain": 256, "random": 256, "repeat": 256, "none": 0, "assumeChange": 0}
    return {
        "policy": reports,
        "policyPass": all(reports[k]["pass"] for k in ("random", "repeat")),
        "selected": counts,
        "firstInspections": sum(c["inspected"] for c in rows),
        "uniqueChecks": sum(c["selected"]["gain"] or c["selected"]["random"] for c in rows),
        "sections": sections,
    }
