"""Paced qualification of the ordinary and paired-revision product endpoints."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from math import ceil
from threading import BoundedSemaphore
from time import perf_counter, sleep

from rtm_product_revision_shadow import (
    AFTER,
    API,
    FIXTURE,
    STAGE_KEYS,
    digest,
    event,
    outcome_signature_payload,
    post_event,
    request_identity,
)

ORDINARY_RATE = 24
COMPARISON_RATE = 1
WINDOWS = 3


def prepare_scope(execute, meta, schema, call, row, queries, results):
    source, name, target = meta["source"], meta["name"], row["query"]
    attempt = digest([FIXTURE, name, "mixed-outcome", row["episode"]])
    packet = call({"scope": name, "plan": meta["plan"], "episode": row["episode"], "lane": 0,
                   "epoch": "outcome", "version": AFTER, "nonce": attempt, "target": target, "profiles": []})
    receipt = packet["receipt"]
    STAGE_KEYS[source].public_key().verify(bytes.fromhex(packet["signature"]),
                                          outcome_signature_payload(meta["plan"], receipt))
    point = meta["points"][target]
    outcome = receipt["outcome"]
    assert outcome == row["actual"]["values"]["parser"]
    assert receipt == {"attempt": attempt, "policy_version": AFTER, "scope": name,
                       "request_sha256": request_identity(**point), "status": "completed", "outcome": outcome}
    observed = event(meta, schema, attempt, 12, AFTER, "observe", point=target, rejected=outcome, receipt=receipt)
    assert post_event(execute, meta, observed) == (201, {"revision": 13, "replayed": False})
    ordinary = f"{API}/{name}/versioned-forecast"
    query = {"attempt": attempt, "policy_version": AFTER, "forecast": {**point, "schema_sha256": schema.digest}}
    status, decision = execute.request("POST", ordinary, query)
    assert status == 200 and decision["status"] == "predicted", (status, decision)
    probability = decision["probability"]
    assert (probability > .5 if outcome else probability < .5), (outcome, decision)
    assert decision == {"attempt": attempt, "policy_version": AFTER, "revision": 13,
                        "status": "predicted", "probability": probability}
    paired = f"{API}/{name}/revision-memory-comparison"
    comparisons = [(paired, case, result | {"revision": 13}) for case, result in zip(queries, results, strict=True)]
    for route, case, expected in comparisons:
        assert execute.request("POST", route, case) == (200, expected)
    return {"ordinary": (ordinary, query, decision),
            "comparisons": comparisons, "restored": comparisons[0][2]}


def send(client, request, due, permits):
    route, payload, expected = request
    try:
        status, response = client.request("POST", route, payload)
        elapsed = (perf_counter() - due) * 1000
        abstained = isinstance(response, dict) and response.get("status") == "abstained"
        return elapsed, "ok" if (status, response) == (200, expected) else f"unexpected-http-{status}", abstained
    except (HTTPException, OSError, ValueError) as exc:
        return (perf_counter() - due) * 1000, type(exc).__name__, False
    finally:
        permits.release()


def distribution(slots, *, ordinary):
    responses = [job.result() for job in slots if job is not None]
    times = sorted(elapsed for elapsed, _, _ in responses)
    counts = Counter(status for _, status, _ in responses)
    p95, p99 = (times[ceil(q * len(times)) - 1] if times else None for q in (.95, .99))
    passed = counts["ok"] == len(slots)
    if ordinary and passed:
        passed = p95 <= 40 and p99 <= 80
    return {"scheduled": len(slots), "completed": len(responses), "matched": counts.pop("ok", 0),
            "abstained": sum(abstained for _, _, abstained in responses), "errors": counts,
            "dropped": len(slots) - len(responses), "p95Ms": p95, "p99Ms": p99, "passed": passed}


def mixed_load(execute, scopes, seconds):
    names = tuple(scopes)
    assert len(names) == 2
    window_seconds = seconds // WINDOWS
    windows = {}
    ordinary_limit, comparison_limit = BoundedSemaphore(64), BoundedSemaphore(12)
    # Stagger arrivals across scopes at the requested rate. Preserve every slot
    # even when all bounded client workers and their queue are occupied.
    ordinary_ticks = ORDINARY_RATE * len(scopes)
    comparison_ticks = {0: names[0], ordinary_ticks // 2 + 1: names[1]}
    with ThreadPoolExecutor(max_workers=16) as ordinary_pool, ThreadPoolExecutor(max_workers=4) as comparison_pool:
        origin = perf_counter() + 1
        for index in range(seconds * ordinary_ticks):
            due = origin + index / ordinary_ticks
            second, tick = divmod(index, ordinary_ticks)
            window = second // window_seconds
            source = names[tick % len(names)]
            scoped = scopes[source]
            if tick == 0 and second % window_seconds == 0:
                print(f"mixed load window {window + 1}/{WINDOWS} at {second}s", file=sys.stderr, flush=True)
            remaining = due - perf_counter()
            if remaining > 0:
                sleep(remaining)
            slots = windows.setdefault((window, source), {"ordinary": [], "comparison": []})
            route, query, expected = scoped["ordinary"]
            attempt = digest([FIXTURE, source, "mixed-query", index])
            request = (route, query | {"attempt": attempt}, expected | {"attempt": attempt})
            work = (ordinary_pool.submit(send, execute, request, due, ordinary_limit)
                    if ordinary_limit.acquire(False) else None)
            slots["ordinary"].append(work)
            if tick in comparison_ticks:
                source = comparison_ticks[tick]
                cases = scopes[source]["comparisons"]
                request = cases[second % len(cases)]
                work = (comparison_pool.submit(send, execute, request, due, comparison_limit)
                        if comparison_limit.acquire(False) else None)
                windows.setdefault((window, source), {"ordinary": [], "comparison": []})["comparison"].append(work)
        sleep(max(0, origin + seconds - perf_counter()))
    results = [{"window": window + 1, "scope": scope,
                **{lane: distribution(slots, ordinary=lane == "ordinary") for lane, slots in lanes.items()}}
               for (window, scope), lanes in sorted(windows.items())]
    rates = {"ordinary": ORDINARY_RATE, "comparison": COMPARISON_RATE}
    passed = all(row[lane]["scheduled"] == window_seconds * rate and row[lane]["passed"]
                 for row in results for lane, rate in rates.items())
    assert len(results) == WINDOWS * len(names)
    return {"seconds": seconds, "secondsPerWindow": window_seconds, "ratesPerScope": rates,
            "scheduledToResponse": True, "windows": results, "passed": passed}
