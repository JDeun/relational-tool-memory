"""Registered exact fixed-point inputs for schema-backed tool predictions."""

from decimal import Decimal

from jsonschema import Draft202012Validator, ValidationError, validators

from rtm_service.decimal_json import decimal_parts


class DecimalMeasurementError(ValueError):
    pass


def decimal_channels(groups):
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected a nonempty list of decimal measurement groups.")
    channels, units = {}, set()
    for group in groups:
        if not isinstance(group, dict) or group.keys() != {"unit", "places", "paths"}:
            raise ValueError("Each decimal group requires unit, places and paths.")
        unit, places, paths = (group[key] for key in ("unit", "places", "paths"))
        if (not isinstance(unit, str) or not unit.strip() or len(unit) > 64 or unit in units
                or type(places) is not int or not 0 <= places <= 18 or not isinstance(paths, list) or not paths):
            raise ValueError("Expected unique decimal units with 0 to 18 places and declared paths.")
        units.add(unit)
        for path in paths:
            if not isinstance(path, list) or not all(isinstance(key, str) for key in path):
                raise ValueError("Decimal measurement paths must be arrays of JSON keys or array indices.")
            coordinate = tuple(path)
            if coordinate in channels:
                raise ValueError("A decimal measurement path may only be declared once.")
            channels[coordinate] = (unit, places)
    return channels


def minor_units(value, places):
    if type(value) not in (int, Decimal):
        raise DecimalMeasurementError("A declared decimal measurement must be an exact JSON number.")
    try:
        negative, digits, exponent = decimal_parts(value)
    except ValueError as exc:
        raise DecimalMeasurementError("A decimal measurement must be finite.") from exc
    if digits == "0":
        return 0
    power = exponent+places
    if power < 0 or len(digits)+power > 16:
        raise DecimalMeasurementError("The value is outside the declared decimal precision or safe integer range.")
    scaled = int(digits)*10**power
    if scaled > 2**53-1:
        raise DecimalMeasurementError("The decimal measurement exceeds the safe integer range.")
    return -scaled if negative else scaled


def decimal_measurements(payload, channels, *, optional_integers=()):
    features = {}
    pending = [((), payload)]
    while pending:
        path, value = pending.pop()
        if path in channels:
            unit, places = channels[path]
            features[("decimal", unit, str(places), "request", *path)] = minor_units(value, places)
        elif type(value) in (Decimal, float) and path not in optional_integers:
            raise DecimalMeasurementError("JSON decimals require a declared measurement path.")
        elif isinstance(value, dict):
            pending.extend(((*path, key), child) for key, child in value.items())
        elif isinstance(value, list):
            pending.extend(((*path, str(index)), child) for index, child in enumerate(value))
    return features


def exact_integer(checker, value):
    if isinstance(value, Decimal):
        return decimal_parts(value)[2] >= 0
    return Draft202012Validator.TYPE_CHECKER.is_type(value, "integer")


def multiple_of(validator, divisor, value, schema):
    if not validator.is_type(value, "number"):
        return
    _, digits, exponent = decimal_parts(value)
    if digits == "0":
        return
    negative, divisor_digits, divisor_exponent = decimal_parts(divisor)
    if negative or divisor_digits == "0":
        yield ValidationError("The registered multipleOf divisor must be positive.")
        return
    difference = exponent-divisor_exponent
    if difference >= 0:
        modulus = int(Decimal(divisor_digits))
        if int(Decimal(digits))*pow(10, difference, modulus) % modulus == 0:
            return
    yield ValidationError("The value is not an exact multiple of the registered divisor.")


ExactDecimalValidator = validators.extend(
    Draft202012Validator, validators={"multipleOf": multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", exact_integer),
)
