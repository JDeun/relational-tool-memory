"""Compare exact JSON Schema arithmetic with an independent rational oracle."""

from decimal import Decimal
from fractions import Fraction
from itertools import product
import json

from rtm_model.decimal_measurement import ExactDecimalValidator
from rtm_model.tool_schema import ToolSchema
from rtm_service.decimal_json import canonical_decimal_json


def main():
    values = [Decimal(f"{n}e{exponent}") for n, exponent in product(range(-30, 31), range(-4, 2))]
    divisors = [Decimal(f"{n}e{exponent}") for n, exponent in product(range(1, 25), range(-4, 2))]
    validators = [ExactDecimalValidator({"multipleOf": divisor}) for divisor in divisors]
    for value in values:
        for divisor, validator in zip(divisors, validators, strict=True):
            assert validator.is_valid(value) == ((Fraction(value)/Fraction(divisor)).denominator == 1), (value, divisor)
        assert json.loads(canonical_decimal_json(value), parse_float=Decimal) == value
    dialect = "https://json-schema.org/draft/2020-12/schema"
    schema = {"$schema": dialect, "$defs": {"amount": {"$schema": dialect, "type": "number",
                                                       "multipleOf": Decimal("1e-30")}}, "$ref": "#/$defs/amount"}
    tool = ToolSchema(schema, decimal_groups=[{"unit": "amount", "places": 2, "paths": [[]]}])
    measurement = tool.measure(Decimal("90071992547409.91"), context={})
    assert next(iter(measurement.values())) == 2**53-1 and tool.document == schema
    print(json.dumps({"run": 312, "rational_divisibility_cases": len(values)*len(divisors), "number_round_trips": len(values),
                      "reference_exact_minor_units": 2**53-1, "original_dialect_preserved": True}, indent=2))


if __name__ == "__main__":
    main()
