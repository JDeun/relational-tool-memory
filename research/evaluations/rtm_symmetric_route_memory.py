"""Check whether invariant learned beliefs improve real diagnostic selection."""

import argparse
from functools import partial
import gzip
import json
from math import fsum
from pathlib import Path
from statistics import mean
import sys

import torch

import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
import rtm_paired_route_acquisition as base
import rtm_signed_route_transfer as signed
import rtm_third_field_acquisition as third

RUN = 567
NAMESPACE = "rtm/567/symmetric-native-routing"
PER_PANEL = base.PER_PANEL
SCOPES = len(base.PANELS) * PER_PANEL
provider = partial(base.provider, namespace=NAMESPACE)
take = partial(third.take, namespace=NAMESPACE)
CORE = ("relation", "individual", "symmetricRelation", "symmetricIndividual", "raw", "contrast", "oracle")
CROSS = {"contrastAtSymmetric": ("contrast", "symmetricRelation"),
         "symmetricAtContrast": ("symmetricRelation", "contrast")}
ARMS = (*CORE, *CROSS)
KEY = "symmetricRelation"


def exchanged(values):
    return values[0], values[2], values[1]


def complement(values):
    return tuple(value ^ 1 for value in values)


@torch.no_grad()
def equivariant(models, kind, values):
    opposite = complement(values)
    views = (values, exchanged(values), opposite, exchanged(opposite))
    descriptors, results = zip(*(base.records(kind, view) for view in views), strict=True)
    x, y = torch.tensor(descriptors, dtype=torch.float32), torch.tensor(results, dtype=torch.float32)
    symmetric = {}
    for name, model in models.items():
        predictions = model(x, y).double().softmax(-1).tolist()
        aligned = [row if index % 2 == 0 else [row[base.swapped(mask)] for mask in range(16)]
                   for index, row in enumerate(predictions)]
        symmetric[name] = tuple(fsum(row[label] for row in aligned for label in (mask, mask ^ 15)) / 8
                                for mask in range(16))
    return symmetric


def choices(prior):
    options = [round(base.risk(prior, prior, candidate), 10) for candidate in (0, 1)]
    return tuple(index for index, score in enumerate(options) if score == min(options))


def verify_symmetry(models, kind, values, beliefs):
    swapped = equivariant(models, kind, exchanged(values))
    reflected = equivariant(models, kind, complement(values))
    differences = [abs(prob - reflected[name][mask]) for name, prior in beliefs.items()
                   for mask, prob in enumerate(prior)]
    differences += [abs(prob - swapped[name][base.swapped(mask)]) for name, prior in beliefs.items()
                    for mask, prob in enumerate(prior)]
    for name, prior in beliefs.items():
        assert set(choices(prior)) == {1 - action for action in choices(swapped[name])}
        for action in (0, 1):
            low, high = (base.forecasts(base.conditional(prior, action, result)) for result in (0, 1))
            assert max(abs(p + q - 1) for p, q in zip(low, high, strict=True)) <= 2e-12
    largest = max(differences)
    assert largest <= 2e-12
    return largest


def decisions(models, raw, contrast, kind, panel, values):
    beliefs = base.candidate_beliefs(models, raw, contrast, kind, values)
    symmetric = equivariant(models, kind, values)
    beliefs.update(symmetricRelation=symmetric["relation"], symmetricIndividual=symmetric["individual"],
                   oracle=base.law(values, base.RELIABILITY[panel], panel != 2))
    selected = {arm: choices(beliefs[arm])[0] for arm in CORE}
    selected.update({arm: selected[planner] for arm, (_, planner) in CROSS.items()})
    return beliefs, selected, symmetric


def read(arm):
    return CROSS[arm][0] if arm in CROSS else arm


def summarise(rows):
    selections = {"all": rows}
    selections.update({panel: rows[index * PER_PANEL:(index + 1) * PER_PANEL] for index, panel in enumerate(base.PANELS)})
    report = {}
    for panel, cohort in selections.items():
        losses = {arm: [mean((probability - observed["rejected"]) ** 2 for probability, observed in
                            zip(row["forecasts"][arm], row["outcomes"], strict=True))
                        for row in cohort] for arm in ARMS}
        gains = {}
        for arm, errors in losses.items():
            if arm == KEY:
                continue
            paired = [p - q for p, q in zip(errors, losses[KEY], strict=True)]
            gains[arm] = {"gain": mean(paired), "interval": grouped.confidence_interval(paired)}
        report[panel] = {"brier": {arm: mean(errors) for arm, errors in losses.items()}, "gains": gains,
                         "newFieldSelections": {arm: sum(row["plans"][arm] == 1 for row in cohort) for arm in ARMS},
                         "candidateDiffersFromOriginal": sum(row["plans"][KEY] != row["plans"]["relation"] for row in cohort),
                         "candidateDiffersFromDirect": sum(row["plans"][KEY] != row["plans"]["contrast"] for row in cohort)}
    return report


def evaluate(models, metadata, calls, release):
    raw, contrast = base.fitted_direct()
    rows, memories = [], []
    largest_delta = 0.
    for episode in range(SCOPES):
        kind = (episode // 4) % len(signed.TOOLS)
        panel = episode // PER_PANEL
        transport = ("openapi", "mcp")[(episode // 16) % 2]
        initial = [take(calls[transport], episode, point, True, point) for point in range(3)]
        values = tuple(packet["rejected"] for packet in initial)
        beliefs, plans, symmetric = decisions(models, raw, contrast, kind, panel, values)
        if episode % 12 == 0:
            largest_delta = max(largest_delta, verify_symmetry(models, kind, values, symmetric))
        rows.append({"episode": episode, "tool": signed.TOOLS[kind], "transport": transport,
                     "initial": initial, "plans": plans})
        memories.append(beliefs)
    plan_seal = grouped.seal(rows)
    for row, beliefs in zip(rows, memories, strict=True):
        call, episode = calls[row["transport"]], row["episode"]
        actual = {action: take(call, episode, base.PROFILES[action], True, 10 + action)
                  for action in sorted(set(row["plans"].values()))}
        row["interventions"] = list(actual.values())
        row["forecasts"] = {arm: base.forecasts(base.conditional(beliefs[read(arm)], action, actual[action]["rejected"]))
                            for arm, action in row["plans"].items()}
    forecast_seal = grouped.seal(rows)
    for row in rows:
        row["outcomes"] = [take(calls[row["transport"]], row["episode"], point, True, 20 + point)
                           for point in base.PROFILES[2:]]
    assert plan_seal == grouped.seal([{k: v for k, v in row.items() if k not in
                                      ("interventions", "forecasts", "outcomes")} for row in rows])
    assert forecast_seal == grouped.seal([{k: v for k, v in row.items() if k != "outcomes"} for row in rows])
    corrections = []
    for row, reference in zip(rows[::12], memories[::12], strict=True):
        episode, call = row["episode"], calls[row["transport"]]
        values = tuple(packet["rejected"] for packet in row["initial"])
        kind, panel = signed.TOOLS.index(row["tool"]), episode // PER_PANEL
        altered, plans_wrong, _ = decisions(models, raw, contrast, kind, panel, (*values[:2], values[2] ^ 1))
        actual = take(call, episode, 2, True, 72)
        current, plans, _ = decisions(models, raw, contrast, kind, panel, (*values[:2], actual["rejected"]))
        assert current == reference and plans == row["plans"] and altered[KEY] != current[KEY]
        active = {base.PROFILES.index(packet["point"]): packet["rejected"] for packet in row["interventions"]}
        reopened = {arm: base.forecasts(base.conditional(current[read(arm)], action, active[action]))
                    for arm, action in plans.items()}
        assert reopened == row["forecasts"]
        corrections.append({"episode": episode, "receipt": actual, "changedPlan": plans_wrong[KEY] != plans[KEY]})
    return {"run": RUN, "release": release, "training": metadata, "planSeal": plan_seal, "forecastSeal": forecast_seal,
            "maxSymmetryDelta": largest_delta, "symbolicSymmetryChecks": len(corrections),
            "summary": summarise(rows), "rows": rows, "corrections": corrections}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--stdio", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(provider, name="Validation across symmetric labelled options", structured=True, payload_model=base.Probe)
        return
    models, metadata = base.load_models(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(models, metadata, dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req)),
                          original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "planSeal": result["planSeal"],
                          "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with (persistent_http_tool(publication=base.API, provider=provider, endpoint=third.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(models, metadata, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
