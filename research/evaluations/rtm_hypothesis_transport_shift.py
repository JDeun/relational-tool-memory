"""Validate the frozen hypothesis prior under a different execution transport and policy mixture."""

import argparse
from contextlib import closing
import json
from math import log
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean, quantiles
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from jsonschema import Draft202012Validator
import torch

from rtm_model.qwen import PersistentRTM
from rtm_relation_hypothesis_slots import HypothesisMemory, evidence_masks
from rtm_relation_role_training import FAMILIES, FEATURES, episode, truth
from rtm_schema_relation_projection import http_tool, mcp_tool, serve_mcp


PRIOR = [0.07145047187805176, -0.5885013341903687, 0.8412188291549683]
PROFILES = ("view", "edit")


def ceiling(database, row):
    return database.execute("""SELECT capacity FROM policy JOIN profile ON strict=route
                               WHERE world=? AND name=? AND modifier=?""",
                            (row["kind"], row["profile"], row["override"])).fetchone()[0]


def openapi_result(path, row):
    with closing(sqlite3.connect(path)) as database:
        maximum = ceiling(database, row)
    schema = Draft202012Validator({"type": "array", "maxItems": maximum})
    return {"rejected": int(not schema.is_valid(["item"] * (2 * row["bad"])))}


def mcp_result(path, row):
    with closing(sqlite3.connect(path)) as database:
        maximum = ceiling(database, row)
        database.execute("CREATE TEMP TABLE preview(n INTEGER, cap INTEGER, CHECK(n <= cap))")
        try:
            database.execute("INSERT INTO preview VALUES (?, ?)", (2 * row["bad"], maximum))
        except sqlite3.IntegrityError as error:
            assert "n <= cap" in str(error)
            return {"rejected": 1}
    return {"rejected": 0}


def cases():
    families = tuple(FAMILIES)
    result = {}
    for protocol_index, protocol in enumerate(("openapi", "mcp")):
        rng = Random(f"rtm/345/heldout/{protocol}")
        for label in ("balanced", "shifted"):
            for index in range(24):
                family = (families[index % 3] if label == "balanced"
                          else "conjunction" if index < 18 else ("one-context", "exclusive")[index % 2])
                world = len(result)
                result[world] = (protocol_index, label, family, *episode(rng, FAMILIES[family]))
    return result


def payload(world, point, nested, *, batch=None):
    a, b, bad = FEATURES[point][4:]
    raw = {"kind": world, "profile": PROFILES[a], "override": b, "bad": bad, "batch": point + 17 if batch is None else batch}
    return {"batch": raw} if nested else raw


def point_of(payload, measurements):
    if measurements is None:
        return None
    row = payload["batch"] if isinstance(payload["batch"], dict) else payload
    context = (1, 0, 0, 0, measurements[row["profile"]], row["override"], row["bad"])
    return FEATURES.index(context)


def summarize(rows, identity):
    scores = {name: mean((row["estimate"][name] - row["actual"])**2 for row in rows) for name in rows[0]["estimate"]}
    delta = [(row["estimate"]["qwen"] - row["actual"])**2 - (row["estimate"]["direct"] - row["actual"])**2
             for row in rows]
    rng = Random(f"rtm/345/bootstrap/{identity}")
    bootstrap = quantiles([mean(rng.choices(delta, k=len(delta))) for _ in range(3000)], n=40, method="inclusive")
    return {"size": len(rows), "brier": scores, "pairedQwenMinusDirect95": [bootstrap[0], bootstrap[-1]],
            "consensus": sum(row["consensus"] is not None for row in rows),
            "consensusErrors": sum(row["consensus"] is not None and int(row["estimate"]["qwen"] >= .5)
                                   != row["actual"] for row in rows)}


@torch.no_grad()
def verify(reader):
    worlds = cases()
    models = {name: HypothesisMemory().eval().requires_grad_(False) for name in ("learned", "uniform", "direct")}
    models["learned"].prior.copy_(torch.tensor(PRIOR))
    models["direct"].prior.copy_(torch.tensor([-log(len(entries)) for entries in FAMILIES.values()]))
    with TemporaryDirectory(prefix="rtm-hypothesis-345-") as folder:
        database = Path(folder) / "tools.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            db.executemany("INSERT INTO profile VALUES (?, ?, ?)", [("view", 0, 7), ("edit", 1, 7)])
            db.execute("CREATE TABLE policy(world INTEGER, route INTEGER, modifier INTEGER, capacity INTEGER)")
            db.executemany("INSERT INTO policy VALUES (?, ?, ?, ?)", [
                (world, a, b, 1 if truth(data[3], 4 * a + 2 * b + 1) else 3)
                for world, data in worlds.items() for a in (0, 1) for b in (0, 1)])
        with http_tool(database, preview=openapi_result) as http, mcp_tool(database, entrypoint=__file__) as mcp:
            tools = (http, mcp)
            rows = []
            for world, (index, cohort, family, _mask, observed, held, sources) in worlds.items():
                _, execute, read, path = tools[index]
                measurements = read("policy")
                sample = payload(world, held, path)
                assert point_of(sample, None) is None and point_of(sample, measurements) == held
                evidence = [(point_of(payload(world, point, path), measurements), execute(payload(world, point, path)))
                            for point in observed]
                assert len(set(sources.values())) == 3
                accepted, rejected = evidence_masks(evidence)
                estimates = {}
                for name, model in models.items():
                    weights, possible = model.write(accepted, rejected)
                    assert possible.any()
                    estimates[name] = model.read(weights, [held]).item()
                outcomes = models["learned"].expected[possible[0], held]
                consensus = int(outcomes[0]) if (outcomes == outcomes[0]).all() else None
                rows.append({"world": world, "protocol": ("openapi", "mcp")[index], "cohort": cohort, "family": family,
                             "consensus": consensus, "estimate": estimates})
            descriptors = torch.tensor([FEATURES[worlds[row["world"]][-2]] for row in rows], dtype=torch.float32)
            probabilities = torch.tensor([row["estimate"]["learned"] for row in rows])
            scores = torch.cat([reader.read_qwen(queries, values) for queries, values in
                                zip(descriptors.split(24), probabilities.split(24), strict=True)]).tolist()
            for row, score in zip(rows, scores, strict=True):
                row["estimate"]["qwen"] = score
            for row in rows:
                index, _, _, mask, _, held, _ = worlds[row["world"]]
                _, execute, _, path = tools[index]
                row["actual"] = execute(payload(row["world"], held, path))
                assert row["actual"] == truth(mask, held)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="hypothesis-slots-345", warmup=False)
    rows = verify(reader)
    groups = {f"{protocol}-{cohort}": summarize(
        [row for row in rows if row["protocol"] == protocol and row["cohort"] == cohort], f"{protocol}-{cohort}")
        for protocol in ("openapi", "mcp") for cohort in ("balanced", "shifted")}
    passed = all(summary["consensusErrors"] == 0 and summary["brier"]["qwen"] - summary["brier"]["direct"] <= .02
                 and (not key.endswith("-balanced") or summary["brier"]["uniform"] - summary["brier"]["qwen"] >= .01)
                 for key, summary in groups.items())
    print(json.dumps({"run": 345, "decision": "keep" if passed else "discard", "groups": groups,
                      "missingInstrumentAbstentions": len(rows), "toolCalls": len(rows) * 6,
                      "actualInterventions": len(rows) * 2, "rows": rows, "approvedCustomerCases": 0,
                      "seconds": monotonic() - started}, indent=2))


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        serve_mcp(Path(sys.argv[2]), execute=mcp_result)
    else:
        main()
