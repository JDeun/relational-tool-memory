"""Exact active revalidation for five real JSON Schema dialects, offline."""

import itertools
import json
from functools import lru_cache
from importlib.metadata import version

import jsonschema

DIALECTS = (
    jsonschema.Draft4Validator,
    jsonschema.Draft6Validator,
    jsonschema.Draft7Validator,
    jsonschema.Draft201909Validator,
    jsonschema.Draft202012Validator,
)
PROBES = (
    ({"const": "old"}, "new"),
    ({"if": {"type": "integer"}, "then": {"minimum": 2}}, 1),
    ({"contains": {"type": "integer"}, "minContains": 2}, [1]),
    ({"prefixItems": [{"type": "string"}]}, [7]),
)
TASKS = (
    ({"contains": {"type": "string"}}, [3, 4]),
    ({"if": {"type": "object"}, "else": {"maxLength": 2}}, "tool"),
    ({"dependentRequired": {"start": ["end"]}}, {"start": 3}),
    ({"prefixItems": [{"type": "integer"}], "items": {"type": "string"}}, [1, "b"]),
)
CONTROLS = (({"minLength": 2}, "ab"), ({"required": ["id"]}, {}))
# A row is a calibration for a dialect, not a per-trial disclosure.
CALIBRATION = ("1111", "0111", "0011", "0001", "0000")
FOLLOWUP = ("1110", "0110", "0010", "0000", "0001")
COLUMNS = tuple(range(4))


def ask(dialect, case):
    schema, instance = case
    dialect.check_schema(schema)
    return int(dialect(schema).is_valid(instance))


def response(dialect, cases):
    return "".join(str(ask(dialect, case)) for case in cases)


def candidates(report):
    return tuple(
        i
        for i, row in enumerate(CALIBRATION)
        if sum(x != y for x, y in zip(report, row, strict=True)) <= 1
    )


def partition(rows, columns):
    buckets = {}
    for i in rows:
        key = tuple(CALIBRATION[i][j] for j in columns)
        buckets.setdefault(key, []).append(i)
    return {k: tuple(v) for k, v in buckets.items()}


@lru_cache(None)
def adaptive(rows, budget):
    # Minimize negative number of identifiable states, then query count, then index.
    best = (-1, 0, -1)
    if budget:
        for j in COLUMNS:
            groups = partition(rows, (j,))
            if len(groups) == 1:
                continue
            children = [adaptive(v, budget - 1) for v in groups.values()]
            best = min(
                best,
                (
                    sum(x[0] for x in children),
                    len(rows) + sum(x[1] for x in children),
                    j,
                ),
            )
    return best


def fixed(groups, budget):
    options = (
        cols for n in range(budget + 1) for cols in itertools.combinations(COLUMNS, n)
    )
    return min(
        options,
        key=lambda cols: (
            -sum(len(partition(rows, cols)) for rows in groups),
            len(cols),
            cols,
        ),
    )


def predict(report, policy, budget, oracle):
    rows = candidates(report)
    if not rows:
        raise ValueError("Report outside declared model")
    if policy == "fixed":
        cols = fixed(GROUPS, budget)
    elif policy == "per_report":
        cols = fixed((rows,), budget)
    elif policy != "adaptive":
        raise ValueError("Unknown policy")
    checks = []
    for t in range(budget):
        if policy == "adaptive":
            j = adaptive(rows, budget - t)[2]
            if j < 0:
                break
        elif t < len(cols):
            j = cols[t]
        else:
            break
        result = oracle(j)
        checks.append([j, result])
        rows = tuple(i for i in rows if int(CALIBRATION[i][j]) == result)
        if not rows:
            raise ValueError("Recheck contradicts calibration")
    return {"checks": checks, "guess": rows[0], "prediction": FOLLOWUP[rows[0]]}


GROUPS = tuple(
    rows for r in itertools.product("01", repeat=4) if (rows := candidates(r))
)


def transcript():
    package = version("jsonschema")
    if package != "4.26.0":
        raise ValueError(package)
    out = []
    for dialect in DIALECTS:
        original = response(dialect, PROBES)
        rows = []
        for j in (-1, *COLUMNS):
            report = "".join(
                str(1 - int(bit)) if i == j else bit for i, bit in enumerate(original)
            )
            runs = {}
            for policy in ("fixed", "per_report", "adaptive"):
                runs[policy] = [
                    predict(
                        report, policy, b, lambda col, d=dialect: ask(d, PROBES[col])
                    )
                    for b in range(3)
                ]
            rows.append({"error_index": j, "report": report, "runs": runs})
        # Only the evaluator sees the future calls and the class label.
        out.append(
            {
                "dialect": dialect.__name__,
                "probes": original,
                "tasks": response(dialect, TASKS),
                "controls": response(dialect, CONTROLS),
                "histories": rows,
            }
        )
    return {"jsonschema": package, "worlds": out}


if __name__ == "__main__":
    print(json.dumps(transcript(), sort_keys=True, indent=2))
