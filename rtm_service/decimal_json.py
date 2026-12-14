"""Canonical JSON numbers for requests that admit exact decimals."""

from decimal import Decimal
import json


def decimal_parts(value):
    """Return a sign, a coefficient with no trailing zeroes, and a power of ten."""
    number = value if isinstance(value, Decimal) else Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Expected a finite decimal value.")
    if number.is_zero():
        return 0, "0", 0
    negative, digits, exponent = number.as_tuple()
    coefficient = "".join(map(str, digits))
    trimmed = coefficient.rstrip("0")
    return negative, trimmed, exponent+len(coefficient)-len(trimmed)


def canonical_decimal_json(value):
    """Serialize numbers without rounding or expanding arbitrary exponents."""
    if type(value) in (int, float, Decimal):
        negative, digits, exponent = decimal_parts(value)
        sign = "-" if negative else ""
        if exponent >= 0 and len(digits)+exponent <= 19:
            return sign+digits+"0"*exponent
        return sign+digits+f"e{exponent}"
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(key)}:{canonical_decimal_json(item)}"
                              for key, item in sorted(value.items())) + "}"
    if isinstance(value, (tuple, list)):
        return "[" + ",".join(map(canonical_decimal_json, value)) + "]"
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def contains_decimal(value):
    """Check decoded JSON when a route must retain its integer-only contract."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, Decimal):
            return True
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False
