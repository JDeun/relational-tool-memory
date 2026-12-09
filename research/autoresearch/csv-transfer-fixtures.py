import csv
import hashlib
import io
import json
import platform


DELIMITERS = (",", ";")
ENCODE_CALLS = 0
DECODE_CALLS = 0
SCOPE_PROBES = 0


def trial(name, flags, writer_mode, quoted, escaped, *, probe=False):
    global ENCODE_CALLS, DECODE_CALLS, SCOPE_PROBES
    marker = hashlib.sha256(f"rtm-csv-054/{name}".encode()).hexdigest()
    rows = [[f"code-{marker[:6]}", f'value-"{marker[6:10]}' if quoted else marker[6:10]],
            [f"unit-{marker[10:16]}", marker[16:20]]]
    output = io.StringIO(newline="")
    escape = "\\" if escaped else None
    writer = csv.writer(output, delimiter=DELIMITERS[writer_mode], escapechar=escape,
                        quoting=csv.QUOTE_NONE if escaped else csv.QUOTE_MINIMAL)
    writer.writerows(rows)
    ENCODE_CALLS += 1
    source = output.getvalue()
    quote_present = None
    if probe:
        SCOPE_PROBES += 1
        quote_present = '"' in source
    DECODE_CALLS += 1
    try:
        decoded = list(csv.reader(io.StringIO(source, newline=""), delimiter=DELIMITERS[flags & 1],
                                  quoting=csv.QUOTE_NONE if flags & 2 else csv.QUOTE_MINIMAL,
                                  escapechar=escape, strict=True))
    except csv.Error:
        decoded = None
    return int(decoded != rows), quote_present


def episode(split, index, query, mode, quoted, escaped=False):
    name = f"{split}-{index}"
    rows = [{"x": flags, "y": trial(f"{name}-support-{flags}", flags, mode, quoted, escaped)[0]}
            for flags in (0, 1)]
    outcome, quote_present = trial(f"{name}-target", query, mode, quoted, escaped, probe=True)
    return {"id": name, "query": query, "rows": rows, "outcome": outcome, "quotePresent": quote_present}


def main():
    training = [episode("train", i, i % 3, i // 3 % 2, i // 6 % 2 == 1) for i in range(48)]
    test = [episode("test", i, 3, i % 2, i // 2 % 2 == 1) for i in range(32)]
    stress = [episode("escaped", i, 3, i % 2, True, escaped=True) for i in range(16)]
    assert all(row["rows"][0]["y"] + row["rows"][1]["y"] == 1 for row in training + test + stress)
    assert all(row["quotePresent"] for row in stress)
    print(json.dumps({"python": platform.python_version(), "training": training, "test": test, "shifted": stress,
                      "writerCalls": ENCODE_CALLS, "readerCalls": DECODE_CALLS, "scopeProbes": SCOPE_PROBES}))


if __name__ == "__main__":
    main()
