"""Witness binary JSON precision loss and verify a lexeme-exact comparison."""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rtm_cross_host_schema_recovery import create_tokens
from rtm_decimal_measurement_trial import minor_unit
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, serve


def exact_minor_units(number):
    try:
        value = Decimal(number)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal input.") from exc
    if not value.is_finite():
        raise ValueError("Expected a finite decimal value.")
    if value.is_zero():
        return 0
    sign, digits, exponent = value.as_tuple()
    coefficient = "".join(map(str, digits))
    trimmed = coefficient.rstrip("0")
    power = exponent+2+len(coefficient)-len(trimmed)
    if power < 0 or len(trimmed)+power > 16:
        raise ValueError("The value exceeds two-place precise measurement bounds.")
    scaled = int(trimmed)*10**power
    if scaled > 2**53-1:
        raise ValueError("The value exceeds the safe integer range.")
    return -scaled if sign else scaled


def verify_api(args):
    with TemporaryDirectory(prefix="rtm-decimal-wire-") as root:
        directory = Path(root)
        schema = ToolSchema({"type": "object", "required": ["amount"], "properties": {"amount": {"type": "number"}}})
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [{"name": "meter", "schema": schema.document, "compound": False,
                                                   "points": [{"payload": {"amount": 0}, "context": {}}]}]}))
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights)
        with serve(directory, options, directory / "rtm.sqlite3", *create_tokens(directory)) as (_, reader, _):
            results = {}
            for literal in ("0", "0.01", "0.010000000000000000001", "90071992547409.91"):
                raw = (f'{{"payload":{{"amount":{literal}}},"context":{{}},"schema_sha256":"{schema.digest}"}}').encode()
                status, message = reader.request("POST", f"{API}/meter/forecast", raw=raw)
                results[literal] = {"status": status, "response": message}
            return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    valid = {"0.01": 1, "1e-2": 1, "-0.00": 0, "1.2300": 123, "90071992547409.91": 2**53-1}
    assert {value: exact_minor_units(value) for value in valid} == valid
    invalid = ("0.010000000000000000001", "90071992547409.92", "1e1000000", "1e-1000000", "NaN")
    for value in invalid:
        try:
            exact_minor_units(value)
        except ValueError:
            continue
        raise AssertionError("An inexact or oversized literal passed the exact conversion.")
    rounded_precision = minor_unit(json.loads(invalid[0]))
    rounded_large = minor_unit(json.loads("90071992547409.91"))
    assert rounded_precision == 1 and rounded_large != valid["90071992547409.91"]
    api = verify_api(args)
    assert api["0"]["status"] == 200 and all(row["status"] == 400 for literal, row in api.items() if literal != "0")
    print(json.dumps({"run": 309, "decision": "exact-wire-required", "raw_exact_units": valid,
                      "rejected_by_exact_conversion": invalid, "rounded_precision_false_acceptance": rounded_precision,
                      "rounded_large_units": rounded_large, "current_product_api": api,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
