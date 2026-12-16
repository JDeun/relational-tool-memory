"""Prospectively score a fixed learned relationship readout across fresh tool policies."""

import argparse
import ast
import base64
import binascii
import gzip
import json
import shlex
import sys
import zlib
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_grouped_memory_training as grouped
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_query_supervision as selection
import rtm_route_local_forecast as local
import torch
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 655
SPLITS = ("a", "b")
TOOLS = ("gzip-stream", "python-type-comments", "literal-tokenizer", "base64-alphabet")
PATH = "/v2/intake/inspect"
PROTOCOL = {**holdout.PUBLICATION, "paths": {PATH: holdout.PUBLICATION["paths"][holdout.PATH]}}


def namespace(split):
    return f"rtm/655/sealed-query-memory/{split}"


def parse(tool, strict, malformed, sequence):
    if tool < 3:
        return local.parse(tool, strict, malformed, sequence)
    marker = f"field_{sequence}"
    try:
        match TOOLS[tool - 3]:
            case "gzip-stream":
                content = gzip.compress(marker.encode(), mtime=0) + (b"extra" if malformed else b"")
                (gzip.decompress if strict else partial(zlib.decompress, wbits=31))(content)
            case "python-type-comments":
                ast.parse(marker + ("  # type: str" if malformed else "") + "\n", type_comments=strict)
            case "literal-tokenizer":
                shlex.split(marker + ("\\" if malformed else ""), posix=strict)
            case "base64-alphabet":
                content = base64.b64encode(marker.encode()) + (b"!" if malformed else b"")
                binascii.a2b_base64(content, strict_mode=strict)
    except (OSError, SyntaxError, ValueError, binascii.Error, zlib.error):
        return 1
    return 0


def provider(role, *, split, envelope=None, checkpoint=None):
    request = envelope if role == "openapi" else checkpoint["envelope"]
    return experiment.provider(role, namespace=namespace(split), parser_executor=parse,
                               calibration_strategies=(holdout.PLANNER,), **request)


def model_choice(args):
    raw = args.selection.read_bytes()
    registered = json.loads(raw)
    assert registered["run"] == selection.RUN
    assert registered["historySha256"] == sha256(args.history.read_bytes()).hexdigest()
    assert registered["sourceSha256"] == sha256(args.source.read_bytes()).hexdigest()
    candidate, diagnostics = selection.choose({int(key): value for key, value in registered["archives"].items()})
    assert candidate == registered["selected"] and candidate in selection.CANDIDATES
    assert diagnostics == registered["diagnostics"]
    return candidate, sha256(raw).hexdigest()


def capture(args, candidate, seal):
    with (persistent_http_tool(publication=PROTOCOL, endpoint=PATH, provider=partial(provider, "openapi", split=args.split)) as http,
          grouped.mcp_tool(__file__, arguments=("--split", args.split), structured=True) as mcp):
        calls = {"openapi": lambda request: http({"envelope": request}),
                 "mcp": lambda request: mcp({"checkpoint": {"envelope": request}})}
        archive, _, _ = holdout.capture_trial(calls, args, namespace=namespace(args.split), tools=TOOLS, run=RUN,
                                              build_models=selection.models, estimator=candidate)
    archive.update(split=args.split, selected=candidate, selectionSha256=seal)
    return archive


def score(tapes, args, candidate, seal):
    def inspect_tape(tape):
        scope = namespace(tape["split"])
        numeric, fitted, reproduced = holdout.audit_readouts(tape, args.history, args.source, namespace=scope,
                                                              tools=TOOLS, build_models=selection.models)
        truth, _ = support.confirm_outcomes(tape, scope, {holdout.PLANNER: numeric}, fitted)
        return truth, reproduced

    return score_splits(tapes, candidate, seal, run=RUN, tool_names=TOOLS, inspect_tape=inspect_tape,
                        auxiliary=(selection.LEARNED,))


def score_splits(tapes, candidate, seal, *, run, tool_names, inspect_tape, auxiliary=()):
    assert len(tapes) == len(SPLITS) and {tape["split"] for tape in tapes} == set(SPLITS)
    assert len({(tape["device"], tape["release"], tape["weightsSha256"]) for tape in tapes}) == 1
    per_split, masks, losses, blocks = {}, [], [], []
    for tape in sorted(tapes, key=lambda item: item["split"]):
        assert tape["run"] == run and tape["selected"] == candidate and tape["selectionSha256"] == seal
        split = tape["split"]
        truth, reproduced = inspect_tape(tape)
        rows, outputs = tape["rows"], tape["forecasts"]
        chosen = np.asarray([row["qwenJoint"] for row in outputs])
        model_delta = float(np.max(np.abs(chosen - np.asarray([row[candidate] for row in outputs]))))
        assert abs(tape["memory"]["maximumLearnedProbabilityDelta"] - model_delta) <= 1e-8
        row_losses = {name: (np.asarray([row[name] for row in outputs]) - truth)**2
                      for name in dict.fromkeys(("qwenJoint", candidate, *auxiliary, *holdout.PRIMARY))}
        losses.append(row_losses)
        blocks.append(support.block_draws(rows))
        masks.extend((row["panel"].startswith("novel/"), row["tool"]) for row in rows)
        per_split[split] = {"cases": len(rows), "calls": tape["physicalCalls"], "independentReplays": reproduced,
                            "forecastSeal": tape["forecastSeal"], "memory": tape["memory"],
                            "brier": {name: float(values.mean()) for name, values in row_losses.items()}}

    brier, gains, gates = paired_summary(losses, blocks, masks, per_split, run=run, tool_names=tool_names)
    gates["modelReplay"] = all(holdout.memory_replay_pass(record["memory"]) for record in per_split.values())
    return {"run": run, "candidate": candidate, "selectionSha256": seal, "gates": gates, "accepted": all(gates.values()),
            "brier": brier, "pairedGains": gains, "splits": per_split}


def paired_summary(losses, blocks, masks, per_split, *, run, tool_names):
    combined = {name: np.concatenate([row[name] for row in losses]) for name in losses[0]}
    novel, tools = np.asarray([row[0] for row in masks]), np.asarray([row[1] for row in masks])
    plan = np.random.default_rng(run).permutation(len(blocks[1]))
    gains = {}
    for name, baseline in combined.items():
        if name == "qwenJoint":
            continue
        gap = baseline - combined["qwenJoint"]
        first, second = (loss[name] - loss["qwenJoint"] for loss in losses)
        bootstrap = (first[blocks[0]].mean(axis=1) + second[blocks[1][plan]].mean(axis=1)) / 2
        gains[name] = {"overall": float(gap.mean()), "novel": float(gap[novel].mean()),
                       "interval": np.quantile(bootstrap, [.025, .975]).tolist(),
                       "byTool": {tool: float(gap[tools == tool].mean()) for tool in tool_names}}
    gates = {"sameEvidence": all(gains[name]["interval"][0] > 0 for name in holdout.PRIMARY)
             and gains["inferredDirect"]["overall"] >= .005,
             "heldFamilies": all(gains[name]["novel"] >= 0 for name in holdout.PRIMARY),
             "toolAndSplitReliability": all(value >= -.01 for name in selection.CONTROLS for value in gains[name]["byTool"].values())
             and all(record["brier"]["qwenJoint"] - record["brier"][name] <= .01
                     for record in per_split.values() for name in selection.CONTROLS)}
    return {name: float(values.mean()) for name, values in combined.items()}, gains, gates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--audit", type=Path, action="append")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp", split=args.split), name="Intake grammar witness", structured=True,
                      payload_model=holdout.Checkpoint)
    else:
        if not all((args.selection, args.history, args.source)) or args.batch < 1:
            parser.error("Supply the registered selection, historical tape, and calibration source")
        candidate, seal = model_choice(args)
        if args.audit:
            result = score([stage.load_archive(path) for path in args.audit], args, candidate, seal)
            print(json.dumps(result, sort_keys=True, indent=2))
        else:
            if not all((args.split, args.checkpoint, args.weights, args.release)):
                parser.error("Physical trials require a split, checkpoint, weights and release")
            result = capture(args, candidate, seal)
            with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
                handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
