import argparse
from collections import OrderedDict
from contextlib import nullcontext
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import signal
from statistics import median
import sys
from time import monotonic, perf_counter_ns

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge
from qwen_joint_pair import examples, model_input, parent_record, teacher
from qwen_joint_pair_cue import scales
from qwen_joint_pair_dispatch import calibration_rows, decisions, input_row, probability, rate
from qwen_joint_pair_prefix import branch_cache, cache_tensors, snapshot
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_pair_revision_plan import (
    CACHE_LIMIT_BYTES, LOADS, METHODS, VERSION_CACHE_ENTRIES, fixture, hits_from_schedule,
    prefix, query_text, rate_text, sessions,
)
from qwen_joint_pair_unequal import REVISIONS
from two_mode_factorized import verify_or_print


CAP_SECONDS = 600


def cache_bytes(*caches):
    allocations = {}
    for cache in caches:
        for tensor in cache_tensors(cache):
            storage = tensor.untyped_storage()
            allocations[storage.data_ptr()] = storage.nbytes()
    return sum(allocations.values())


class VersionedPrefixCache:
    def __init__(self, base):
        self.base = base
        self.versions = OrderedDict()

    def get(self, key, prefill):
        hit = key in self.versions
        if hit:
            self.versions.move_to_end(key)
        else:
            if len(self.versions) == VERSION_CACHE_ENTRIES:
                self.versions.popitem(last=False)
            self.versions[key] = prefill(branch_cache(self.base))
        return self.versions[key], hit

    def stored_bytes(self):
        return cache_bytes(self.base, *self.versions.values())


@torch.no_grad()
def measure(checkpoint, support, cases, schedule, weights):
    import transformers

    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    signal.alarm(CAP_SECONDS)
    started = monotonic()
    layer_path = f"model.language_model.layers.{AFTER_LAYER}"
    layer = model.get_submodule(layer_path)
    bridge = QwenBridge(layer_path).to(device)
    bridge.load_state_dict(weights, strict=True)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    answers = [tokens(word).item() for word in (" no", " yes")]

    def forward(ids, memory=None, previous=None, *, save=False):
        def inject(_layer, _args, hidden):
            final = hidden[:, -1].to(dtype=bridge.projection.dtype)
            adjusted = (final + bridge(final, memory)).to(dtype=hidden.dtype)
            return torch.cat((hidden[:, :-1], adjusted.unsqueeze(1)), dim=1)

        with layer.register_forward_hook(inject) if memory is not None else nullcontext():
            result = model(ids, past_key_values=previous, use_cache=save, logits_to_keep=1)
        return result.logits[0, -1, answers].tolist(), result.past_key_values

    def memory_for(row, question):
        _, memory = model_input([row], question, "addressed", device)
        return memory

    def full(arm, row, question, ids=None):
        lead = prefix(row[0])
        if arm == "adapter":
            return forward(tokens(lead + question), memory_for(row, question))[0]
        rendered = lead + rate_text(row[1]) + question
        full_ids = tokens(rendered)
        if ids is not None:
            assert torch.equal(full_ids, ids)
        return forward(full_ids)[0]

    training = examples(support["train"])
    neutral = [row for row in training if row[2] == 8]
    target = teacher(training)
    calibration = []
    for template in range(2):
        question = query_text("a11ce5", template)
        fits = {}
        for arm in ("adapter", "text_common"):
            def measured(rows):
                pairs = [full(arm, row, question) for row in calibration_rows(arm, rows)]
                return [yes - no for no, yes in pairs]
            fits[arm] = {"anchor": measured(neutral), "training": measured(training)}
        calibration.append(fits)

    policies = [{arm: scales(fit["training"], target, fit["anchor"])["byCue"]
                 for arm, fit in calibrations.items()} for calibrations in calibration]

    def choose(arm, cue, template, odds):
        name = "adapter" if arm == "adapter" else "text_common"
        return decisions(probability(odds[1] - odds[0], calibration[template][name]["anchor"][cue],
                                     policies[template][name][cue]))

    def run_request(arm, owner, case, revision, question):
        question_ids = tokens(question)
        ratio = rate(case, revision) if arm != "adapter" else None
        events, hit = [], None
        if arm == "text_lru":
            def prefill(previous):
                start = torch.cuda.Event(enable_timing=True)
                finish = torch.cuda.Event(enable_timing=True)
                start.record()
                version = forward(tokens(rate_text(ratio)), previous=previous, save=True)[1]
                finish.record()
                events.extend((start, finish))
                return version
            version, hit = owner.get(ratio, prefill)
            past, payload, memory = branch_cache(version), question_ids, None
        elif arm == "text_common":
            past, memory = branch_cache(owner.base), None
            payload = torch.cat((tokens(rate_text(ratio)), question_ids), dim=1)
        else:
            row = input_row(arm, case, revision)
            past, payload, memory = branch_cache(owner.base), question_ids, memory_for(row, question)
        raw, branch = forward(payload, memory, past, save=True)
        return raw, hit, events, branch

    first = schedule[0]["requests"][0]
    warm_question = query_text(first["id"], first["template"])
    warm_base = forward(tokens(prefix(cases[first["case"]]["rare"])), save=True)[1]
    for arm in METHODS:
        run_request(arm, VersionedPrefixCache(warm_base), cases[first["case"]], first["revision"], warm_question)
    del warm_base

    reports = []
    for session in schedule:
        measured = {}
        cue = session["cue"]
        for arm in session["order"]:
            torch.cuda.synchronize(device)
            begun = perf_counter_ns()
            base_text = prefix(cue)
            base_ids = tokens(base_text)
            owner = VersionedPrefixCache(forward(base_ids, save=True)[1])
            torch.cuda.synchronize(device)
            setup_ns = perf_counter_ns() - begun
            signature = snapshot(owner.base)
            steps = []
            stored = owner.stored_bytes()
            temporary = 0
            for request in session["requests"]:
                case = cases[request["case"]]
                torch.cuda.synchronize(device)
                tick = perf_counter_ns()
                question = query_text(request["id"], request["template"])
                raw, hit, events, branch = run_request(arm, owner, case, request["revision"], question)
                selected = choose(arm, cue, request["template"], raw)
                torch.cuda.synchronize(device)
                elapsed = perf_counter_ns() - tick
                version_ns = round(events[0].elapsed_time(events[1]) * 1e6) if events else 0
                steps.append({"logits": raw, "choices": selected, "hit": hit, "versionNs": version_ns,
                              "ns": elapsed})
                resident = owner.stored_bytes()
                scratch = cache_bytes(branch, owner.base, *owner.versions.values()) - resident
                del branch
                stored = max(stored, resident)
                temporary = max(temporary, scratch)
                assert stored <= CACHE_LIMIT_BYTES
            measured[arm] = {"setupNs": setup_ns, "peakStoredBytes": stored,
                             "peakTemporaryBytes": temporary, "steps": steps}
            assert snapshot(owner.base) == signature
            del owner
        probe = session["requests"][0]
        case = cases[probe["case"]]
        question = query_text(probe["id"], probe["template"])
        quality = {}
        lead = prefix(cue)
        with_cache = VersionedPrefixCache(forward(tokens(lead), save=True)[1])
        signature = snapshot(with_cache.base)
        for arm in METHODS:
            points = []
            for rev in REVISIONS:
                row = input_row(arm, case, rev)
                assert torch.equal(tokens(lead + question), torch.cat((tokens(lead), tokens(question)), dim=1))
                ids = None
                if arm != "adapter":
                    ids = torch.cat((tokens(lead), tokens(rate_text(row[1])), tokens(question)), dim=1)
                replayed = full(arm, row, question, ids)
                resumed, _, _, _ = run_request(arm, with_cache, case, rev, question)
                points.append({"full": replayed, "cached": resumed})
            quality[arm] = points
        assert snapshot(with_cache.base) == signature
        del with_cache
        reports.append({"name": session["name"], "methods": measured, "quality": quality})
        print(f"155: {session['name']} finished at {monotonic() - started:.1f}s", file=sys.stderr, flush=True)
    seconds = monotonic() - started
    signal.alarm(0)
    assert seconds <= CAP_SECONDS
    return {"model": MODEL, "revision": REVISION, "files": FILES, "device": "cuda", "precision": "float32",
            "gpu": torch.cuda.get_device_name(device), "transformers": transformers.__version__, "seconds": seconds,
            "pytorch": torch.__version__, "calibration": calibration, "sessions": reports}


def score(record, support, cases, schedule):
    assert (record["model"], record["revision"], record["files"], record["device"], record["precision"],
            record["transformers"], record["gpu"]) == (MODEL, REVISION, FILES, "cuda", "float32", "5.14.0", "NVIDIA GB10")
    assert 0 < record["seconds"] <= CAP_SECONDS
    target = teacher(examples(support["train"]))
    fits = record["calibration"]
    assert len(fits) == 2
    laws = [{arm: scales(fit["training"], target, fit["anchor"])["byCue"] for arm, fit in entry.items()} for entry in fits]

    def forecast(arm, cue, template, logits):
        name = "adapter" if arm == "adapter" else "text_common"
        no, yes = logits
        assert isfinite(no) and isfinite(yes)
        return probability(yes - no, fits[template][name]["anchor"][cue], laws[template][name][cue])

    summaries = []
    for session, report in zip(schedule, record["sessions"], strict=True):
        assert session["name"] == report["name"] and list(report["methods"]) == session["order"]
        cue, requests = session["cue"], session["requests"]
        assert set(report["quality"]) == set(METHODS)
        expected_hits = hits_from_schedule(cases, requests)
        costs = {}
        for arm, data in report["methods"].items():
            assert 0 < data["peakStoredBytes"] <= CACHE_LIMIT_BYTES and data["setupNs"] > 0
            assert data["peakTemporaryBytes"] > 0
            for request, step, hit in zip(requests, data["steps"], expected_hits, strict=True):
                assert step["hit"] == (hit if arm == "text_lru" else None)
                assert 0 <= step["versionNs"] < step["ns"]
                assert (step["versionNs"] > 0) == (arm == "text_lru" and not hit)
                value = forecast(arm, cue, request["template"], step["logits"])
                assert step["choices"] == decisions(value)
            costs[arm] = {"totalNs": data["setupNs"] + sum(step["ns"] for step in data["steps"]),
                          "peakStoredBytes": data["peakStoredBytes"], "peakTemporaryBytes": data["peakTemporaryBytes"],
                          "hits": sum(step["hit"] is True for step in data["steps"])}
        max_logit, max_probability, differences, restore = 0.0, 0.0, 0, 0.0
        template = requests[0]["template"]
        for arm, comparisons in report["quality"].items():
            predicted = []
            for _, row in zip(REVISIONS, comparisons, strict=True):
                full, cached = row["full"], row["cached"]
                max_logit = max(max_logit, *(abs(a - b) for a, b in zip(full, cached, strict=True)))
                p = forecast(arm, cue, template, full)
                q = forecast(arm, cue, template, cached)
                max_probability = max(max_probability, abs(p - q))
                differences += sum(a != b for a, b in zip(decisions(p), decisions(q), strict=True))
                predicted.append(q)
            if arm == "adapter":
                clean, _, restored = predicted
                restore = abs(restored - clean)
                differences += sum(a != b for a, b in zip(decisions(clean), decisions(restored), strict=True))
        faster_text = min(costs[arm]["totalNs"] for arm in METHODS if arm != "adapter")
        summaries.append({"name": session["name"], "load": session["load"], "costs": costs,
                          "pairedSaving": 1 - costs["adapter"]["totalNs"] / faster_text,
                          "maxLogitError": max_logit, "maxProbabilityError": max_probability,
                          "differentChoices": differences, "restoreError": restore,
                          "qualityKeep": max_logit <= 0.001 and max_probability <= 0.0002 and differences == 0
                          and restore <= 1e-6})
    savings = {load: median(row["pairedSaving"] for row in summaries if row["load"] == load) for load in LOADS}
    keep = all(row["qualityKeep"] for row in summaries) and savings["changing"] >= 0.15 and savings["stable"] >= -0.05
    return {"keep": keep, "medianPairedSavingByLoad": savings, "sessions": summaries}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    cases, evidence = fixture()
    schedule = sessions(cases)
    raw = sys.stdin.buffer.read()
    support = json.loads(raw)
    assert support["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed = parent["stages"][1]["data"]["weights"]
    schedule_digest = sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()
    identity = {"run": "155", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": addressed["sha256"], "scheduleDigest": schedule_digest, **evidence}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
    else:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, addressed)
        record = {**identity, **measure(args.checkpoint, support, cases, schedule, weights)}
    verify_or_print({**record, "scores": score(record, support, cases, schedule)}, args.verify)


if __name__ == "__main__":
    main()
