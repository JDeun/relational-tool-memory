"""Concurrent timing of a complete versioned forecast and actual tool operation."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Barrier
from time import monotonic, perf_counter, sleep

from rtm_service.versioned_execution import execute_versioned
from rtm_field_readiness import quantiles
from rtm_schema_dual_instruments import HELD_PROFILES


def exercise_versioned_load(arms, providers, capture, *, select_profile, count, duration, window_seconds=None,
                            selected=None):
    if selected is None:
        selected = {name: next(index for index in sorted(set(range(len(arm.rows))) - arm.touched)
                               if arm.predict(index, route="forecast")["status"] == "abstained"
                               and arm.predict(index)["status"] == "tentative")
                    for name, arm in arms.items()}
    for name, index in selected.items():
        arms[name].activate_point(index)
    barrier = Barrier(7, timeout=15)
    origin = monotonic()
    until = origin + duration

    def worker(name, worker_id):
        arm = arms[name]
        path, (_, read, execute, _) = providers[name]
        query = {key: value for key, value in arm.query(selected[name]).items() if key != "measurements"}
        stages, outcomes, ordinal, errors = defaultdict(list), Counter(), 0, 0
        windows = defaultdict(list)
        basis = None

        def measure(stage, fn, *args, **kwargs):
            started = perf_counter()
            value = fn(*args, **kwargs)
            stages[stage].append((perf_counter() - started) * 1000)
            return value

        def snapshot(request):
            nonlocal basis
            basis = measure("snapshot", read, request)
            return basis

        def forecast(envelope):
            return measure("admissionAndForecast", capture.forecast, arm, envelope, verify_replay=False)

        def dispatch_and_execute(request, version, attempt):
            measure("dispatchGrant", capture.dispatch, arm, version, attempt)
            return measure("providerExecution", execute, request, version, attempt)

        barrier.wait()
        while (arrived := monotonic()) < until:
            attempt = sha256(f"load/{name}/{worker_id}/{ordinal}".encode()).hexdigest()
            started = perf_counter()
            result = execute_versioned(query, attempt, snapshot=snapshot, forecast=forecast, execute=dispatch_and_execute,
                                       evidence_scope=name if capture.receipt_required else None)
            measure("outcome", capture.outcome, arm, result, verify_replay=False)
            elapsed = (perf_counter() - started) * 1000
            stages["endToEnd"].append(elapsed)
            outcomes[result["status"]] += 1
            if window_seconds is not None:
                bucket = int((arrived - origin) // window_seconds)
                windows[bucket].append((elapsed, result["status"]))
            if result["status"] == "completed":
                # The independent provider used an actual JSON Schema or
                # SQLite validation, which must agree with its atomic snapshot.
                first, second = (basis["measurements"][channel] for channel in arm.channels)
                expected = query["payload"]["batch"]["bad"] if arm.nesting else query["payload"]["bad"]
                truth = (first ^ second) & expected
                probability = result["forecast"].get("probability")
                errors += result["outcome"] != truth or (probability is not None and int(probability >= .5) != truth)
            else:
                errors += count(path, attempt) != 0
            ordinal += 1
        return name, stages, outcomes, errors, windows

    def rotate():
        path, _ = providers["http"]
        arm = arms["http"]
        original = HELD_PROFILES.index(arm.rows[selected["http"]]["profile"])
        total = 0
        barrier.wait()
        while monotonic() < until:
            select_profile(path, arm.kind, HELD_PROFILES[original ^ (total % 2)])
            total += 1
            sleep(.12)
        return total

    with ThreadPoolExecutor(max_workers=7) as pool:
        work = [pool.submit(worker, name, index) for name in arms for index in range(3)]
        rotations = pool.submit(rotate)
        reports = [work_result.result() for work_result in work]
        changes = rotations.result()
    stages, totals = defaultdict(list), defaultdict(Counter)
    for name, times, states, _, _ in reports:
        totals[name].update(states)
        for stage, samples in times.items():
            stages[stage].extend(samples)
    timings = {phase: dict(zip(("p95Ms", "p99Ms"), quantiles(samples), strict=True)) for phase, samples in stages.items()}
    errors = sum(row[3] for row in reports)
    gates = {"minimumExecutionsPerScope": all(states["completed"] >= 1000 for states in totals.values()),
             "minimumConflicts": totals["http"]["policy_changed"] >= 12, "noOtherScopeConflicts": not totals["mcp"]["policy_changed"],
             "noIncorrectOutcome": errors == 0, "p95": timings["endToEnd"]["p95Ms"] <= 40,
             "p99": timings["endToEnd"]["p99Ms"] <= 80}
    by_window = {}
    if window_seconds is not None:
        for index in range(int(duration // window_seconds)):
            distribution, outcomes = [], defaultdict(Counter)
            for name, _, _, _, windows in reports:
                for elapsed, status in windows.get(index, ()):
                    distribution.append(elapsed)
                    outcomes[name][status] += 1
            p95, p99 = quantiles(distribution) if distribution else (None, None)
            accepted = (all(outcomes[name]["completed"] >= 1000 for name in arms)
                        and outcomes["http"]["policy_changed"] >= 12 and not outcomes["mcp"]["policy_changed"]
                        and p95 is not None and p95 <= 40 and p99 <= 80)
            by_window[index + 1] = {"p95Ms": p95, "p99Ms": p99, "outcomes": {name: dict(s) for name, s in outcomes.items()},
                                    "accepted": accepted}
        gates["allWindows"] = all(window["accepted"] for window in by_window.values())
    windows_report = {"windows": by_window, "windowSeconds": window_seconds} if window_seconds is not None else {}
    return {"durationSeconds": duration, "policyUpdates": changes, "outcomes": {name: dict(s) for name, s in totals.items()},
            "latency": timings, "unexpectedResults": errors, "gates": gates, "accepted": all(gates.values()), **windows_report}
