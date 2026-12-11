import argparse
from hashlib import sha256
import json
import random

from qwen_joint_pair_dispatch import fixture, rate
from qwen_joint_pair_unequal import REVISIONS


METHODS = ("adapter", "text_common", "text_lru")
TOOLS = ("compression", "csv")
LOADS = ("stable", "changing")
QUERY_TEMPLATES = ("Job {id}. Will the next decoder fail? Answer:",
                   "Run {id}. Is the next operation expected to fail? Answer:")
CACHE_LIMIT_BYTES = 64 * 1024**2
VERSION_CACHE_ENTRIES = 2


def prefix(cue):
    return f"Earlier decoder failure bit: {cue}."


def rate_text(probability):
    return f" Failure rate: {probability}."


def query_text(request_id, template):
    return "\n" + QUERY_TEMPLATES[template].format(id=request_id)


def sessions(cases):
    observed = {(case["tool"], case["n"], case["rare"], case["truth"], case["count"]): i
                for i, case in enumerate(cases)}
    assert len(observed) == len(cases) == 112
    schedule = []
    for tool in TOOLS:
        for n in (4, 8):
            for cue in (0, 1):
                truth = 1 + 2 * cue
                for load in LOADS:
                    name = f"{tool}/{n}/{cue}/{load}"
                    requests = []
                    for block in range(n + 1):
                        count = n // 2 if load == "stable" else block
                        index = observed[tool, n, cue, truth, count]
                        for revision in REVISIONS:
                            number = len(requests)
                            request_id = sha256(f"rtm/155/{name}/{number}".encode()).hexdigest()[:10]
                            requests.append({"case": index, "revision": revision, "id": request_id,
                                             "template": number % len(QUERY_TEMPLATES)})
                    schedule.append({"name": name, "cue": cue, "load": load, "requests": requests})
    ids = [request["id"] for session in schedule for request in session["requests"]]
    assert len(schedule) == 16 and len(set(ids)) == len(ids) == 336
    rng = random.Random(15501)
    rng.shuffle(schedule)
    for session in schedule:
        order = list(METHODS)
        rng.shuffle(order)
        session["order"] = order
    return schedule


def hits_from_schedule(cases, requests):
    """Reference for cache hit receipts. Starts empty for each measured session."""
    recent = []
    hits = []
    for request in requests:
        probability = rate(cases[request["case"]], request["revision"])
        found = probability in recent
        if found:
            recent.remove(probability)
        recent.append(probability)
        if len(recent) > VERSION_CACHE_ENTRIES:
            recent.pop(0)
        hits.append(found)
    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()
    cases, evidence = fixture()
    schedule = sessions(cases)
    if args.schedule:
        print(json.dumps(schedule, indent=2))
        return
    sessions_by_load = {load: [session for session in schedule if session["load"] == load] for load in LOADS}
    results = {}
    for load, group in sessions_by_load.items():
        hits = [hit for session in group for hit in hits_from_schedule(cases, session["requests"])]
        results[load] = {"sessions": len(group), "requests": len(hits), "expectedTextLruHits": sum(hits)}
    digest = sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()
    print(json.dumps({**evidence, "scheduleDigest": digest, "loads": results}, indent=2))


if __name__ == "__main__":
    main()
