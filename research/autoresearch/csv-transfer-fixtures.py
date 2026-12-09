import base64
import csv
import hashlib
import io
import json
import platform
import sys


DELIMITERS = (",", ";")
ENCODE_CALLS = 0
DECODE_CALLS = 0
SCOPE_PROBES = 0


def records(name, quoted):
    marker = hashlib.sha256(f"rtm-csv-054/{name}".encode()).hexdigest()
    return [[f"code-{marker[:6]}", f'value-"{marker[6:10]}' if quoted else marker[6:10]],
            [f"unit-{marker[10:16]}", marker[16:20]]]


def encode(rows, writer_mode, escaped, *, line_ending="\r\n"):
    global ENCODE_CALLS
    output = io.StringIO(newline="")
    escape = "\\" if escaped else None
    writer = csv.writer(output, delimiter=DELIMITERS[writer_mode], escapechar=escape, lineterminator=line_ending,
                        quoting=csv.QUOTE_NONE if escaped else csv.QUOTE_MINIMAL)
    writer.writerows(rows)
    ENCODE_CALLS += 1
    return output.getvalue()


def decode_rows(source, flags, escaped):
    escape = "\\" if escaped else None
    return list(csv.reader(io.StringIO(source, newline=""), delimiter=DELIMITERS[flags & 1],
                           quoting=csv.QUOTE_NONE if flags & 2 else csv.QUOTE_MINIMAL,
                           escapechar=escape, strict=True))


def decode_failure(source, rows, flags, escaped):
    global DECODE_CALLS
    DECODE_CALLS += 1
    try:
        decoded = decode_rows(source, flags, escaped)
    except csv.Error:
        decoded = None
    return int(decoded != rows)


def trial(name, flags, writer_mode, quoted, escaped, *, probe=False):
    global SCOPE_PROBES
    rows = records(name, quoted)
    source = encode(rows, writer_mode, escaped)
    quote_present = None
    if probe:
        SCOPE_PROBES += 1
        quote_present = '"' in source
    return decode_failure(source, rows, flags, escaped), quote_present


def episode(split, index, query, mode, quoted, escaped=False):
    name = f"{split}-{index}"
    rows = [{"x": flags, "y": trial(f"{name}-support-{flags}", flags, mode, quoted, escaped)[0]}
            for flags in (0, 1)]
    outcome, quote_present = trial(f"{name}-target", query, mode, quoted, escaped, probe=True)
    return {"id": name, "query": query, "rows": rows, "outcome": outcome, "quotePresent": quote_present}


def worker_support(name, mode, jobs, capture=False):
    support = []
    for job in range(jobs):
        flags = job % 2
        rows = records(f"{name}-job-{job}", False)
        source = encode(rows, mode, False)
        support.append({"x": flags, "normal": decode_failure(source, rows, flags, False),
                        "drifted": decode_failure(source, rows, flags ^ 1, False)})
        if capture:
            support[-1].update({"bytes": base64.b64encode(source.encode()).decode(), "flags": flags,
                                "expected": rows})
    return support


def main():
    if sys.argv[1:] == ["restore-latched-pairs"]:
        results = []
        for pair in json.load(sys.stdin):
            override = int(pair["latched"])
            results.append([decode_failure(job["source"], job["expected"], job["flags"] ^ override, False)
                            for job in pair["jobs"]])
        print(json.dumps({"readerCalls": DECODE_CALLS, "results": results}))
        return
    if sys.argv[1:] == ["restore-plain"]:
        request = json.load(sys.stdin)
        print(json.dumps(decode_rows(request["source"], request["flags"], False)))
        return
    if sys.argv[1:] == ["shared-payloads"]:
        examples = []
        for index in range(32):
            rows = [[chr(65 + index // 26), chr(65 + index % 26)]]
            source = encode(rows, 0, False, line_ending="\n")
            reader = index % 2
            examples.append({"id": f"shared-{index}", "input": source, "reader": reader,
                             "outcome": decode_failure(source, rows, reader, False)})
        print(json.dumps({"python": platform.python_version(), "examples": examples, "readerCalls": DECODE_CALLS}))
        return
    training = [episode("train", i, i % 3, i // 3 % 2, i // 6 % 2 == 1) for i in range(48)]
    new_csv = sys.argv[1:] == ["worker-probes", "080"]
    worker_args = ["worker-probes"] if new_csv else sys.argv[1:]
    if worker_args in (["worker-settings"], ["worker-calibration"], ["worker-audits"], ["worker-probes"]):
        cases = []
        capture = worker_args == ["worker-probes"]
        cohort = "worker-080" if new_csv else "worker"
        for index in range(32 if new_csv else 16):
            mode = index % 2
            name = f"{cohort}-{index}"
            support = worker_support(name, mode, 11, capture=capture)
            if capture:
                rows = records(f"{name}-target", False)
                source = encode(rows, mode, False)
                outcome = decode_failure(source, rows, 3, False)
                cases.append({"query": 3, "support": support, "outcome": outcome,
                              "target": {"bytes": base64.b64encode(source.encode()).decode(),
                                         "flags": 3, "expected": rows}})
                probes = []
                for probe in range(5):
                    rows = records(f"{name}-probe-{probe}", False)
                    source = encode(rows, 0, False)
                    probes.append({"bytes": base64.b64encode(source.encode()).decode(), "flags": 0, "expected": rows,
                                   "normal": decode_failure(source, rows, 0, False),
                                   "drifted": decode_failure(source, rows, 1, False)})
                cases[-1]["probes"] = probes
            else:
                outcome, _ = trial(f"{name}-target", 3, mode, False, False)
                cases.append({"query": 3, "support": support, "outcome": outcome})
        calibration = []
        if worker_args != ["worker-settings"]:
            calibration = [{"query": 3, "support": worker_support(f"worker-cal-{i}", i % 2, 3)}
                           for i in range(8)]
        if worker_args == ["worker-audits"] or capture:
            for i, row in enumerate(calibration):
                row["outcome"], _ = trial(f"worker-cal-{i}-target", 3, i % 2, False, False)
        print(json.dumps({"training": training, "cases": cases, "calibration": calibration,
                          "readerCalls": DECODE_CALLS}))
        return
    if sys.argv[1:] == ["contract-pairs"]:
        pairs = []
        for index in range(32):
            mode = index % 2
            before_escape = index // 2 % 2 == 0
            uses_escape = not before_escape
            name = f"contract-{index}"
            rows = records(f"{name}-target", True)
            source = encode(rows, mode, True)
            support = [{"x": flags, "y": trial(f"{name}-support-{flags}", flags, mode, True, True)[0]}
                       for flags in (0, 1)]
            pairs.append({"id": name, "input": source, "query": 3, "rows": support,
                          "oldEscape": before_escape, "newEscape": uses_escape,
                          "oldOutcome": decode_failure(source, rows, 3, before_escape),
                          "outcome": decode_failure(source, rows, 3, uses_escape)})
        print(json.dumps({"python": platform.python_version(), "training": training, "pairs": pairs,
                          "writerCalls": ENCODE_CALLS, "readerCalls": DECODE_CALLS}))
        return
    test = [episode("test", i, 3, i % 2, i // 2 % 2 == 1) for i in range(32)]
    stress = [episode("escaped", i, 3, i % 2, True, escaped=True) for i in range(16)]
    assert all(row["rows"][0]["y"] + row["rows"][1]["y"] == 1 for row in training + test + stress)
    assert all(row["quotePresent"] for row in stress)
    print(json.dumps({"python": platform.python_version(), "training": training, "test": test, "shifted": stress,
                      "writerCalls": ENCODE_CALLS, "readerCalls": DECODE_CALLS, "scopeProbes": SCOPE_PROBES}))


if __name__ == "__main__":
    main()
