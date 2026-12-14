"""Extract JSON input contracts without connecting to external schema references."""

from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from urllib.parse import unquote

from jsonschema import Draft202012Validator
from referencing import Registry

from rtm_service.decimal_json import canonical_decimal_json, contains_decimal

from .decimal_measurement import DecimalMeasurementError, ExactDecimalValidator, decimal_channels, decimal_measurements
from .discovery import measurements


PRESENCE_DOMAIN = "rtm/json-field-presence/1"


def declared_presence_paths(paths):
    if (not isinstance(paths, list) or not 1 <= len(paths) <= 16
            or any(not isinstance(path, list) or not all(isinstance(part, str) for part in path) for path in paths)):
        raise ValueError("Expected up to 16 presence paths expressed as JSON keys or array indices.")
    coordinates = tuple(sorted(tuple(path) for path in paths))
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("Presence measurement paths must be distinct.")
    return coordinates


def presence(value, path):
    for part in path:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isascii() and part.isdecimal() and len(part) <= len(str(len(value))):
            index = int(part)
            if str(index) != part or index >= len(value):
                return 0
            value = value[index]
        else:
            return 0
    return 1 if value is None else 2


def subschemas(schema):
    for keyword in ("items", "contains", "additionalProperties", "unevaluatedProperties", "unevaluatedItems",
                    "propertyNames", "not", "if", "then", "else"):
        yield schema.get(keyword)
    for keyword in ("prefixItems", "allOf", "anyOf", "oneOf"):
        children = schema.get(keyword)
        if isinstance(children, list):
            yield from children
    for keyword in ("$defs", "properties", "patternProperties", "dependentSchemas"):
        children = schema.get(keyword)
        if isinstance(children, dict):
            yield from children.values()


def check_references(schema):
    for keyword in ("$ref", "$dynamicRef", "$id"):
        if keyword in schema and not (isinstance(schema[keyword], str) and schema[keyword].startswith("#")):
            raise ValueError("Only document-local schema references and identifiers are supported.")


def local_references(schema):
    if isinstance(schema, dict):
        check_references(schema)
        for child in subschemas(schema):
            local_references(child)


def pointer(document, ref):
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError("Expected a document-local JSON pointer.")
    value = document
    for item in unquote(ref[2:]).split("/"):
        key = item.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) and key.isascii() and key.isdigit() else value[key]
    return value


def decimal_validator_document(document):
    """Keep one exact Draft 2020-12 validator when resolving local schemas."""
    validated = deepcopy(document)
    pending = [validated]
    if isinstance(validated, dict) and isinstance(validated.get("components"), dict):
        components = validated["components"].get("schemas")
        if isinstance(components, dict):
            pending.extend(components.values())
    visited = set()
    while pending:
        schema = pending.pop()
        if not isinstance(schema, dict) or id(schema) in visited:
            continue
        visited.add(id(schema))
        if "$schema" in schema:
            dialect = schema.pop("$schema")
            if not isinstance(dialect, str) or dialect.removesuffix("#") != Draft202012Validator.META_SCHEMA["$id"]:
                raise ValueError("Exact decimal measurements require JSON Schema Draft 2020-12.")
        check_references(schema)
        pending.extend(subschemas(schema))
        for key in ("$ref", "$dynamicRef"):
            reference = schema.get(key, "")
            if reference.startswith("#/"):
                try:
                    pending.append(pointer(validated, reference))
                except (KeyError, IndexError, TypeError, OverflowError) as exc:
                    raise ValueError("A local decimal schema reference could not be resolved.") from exc
    return validated


def string_domains(document):
    domains = defaultdict(set)

    def visit(schema, path, visiting):
        if not isinstance(schema, dict):
            return
        values = schema.get("enum")
        if values is None and "const" in schema:
            values = [schema["const"]]
        if isinstance(values, list) and all(isinstance(value, str) for value in values):
            domains[path].update(values)
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and ref not in visiting:
            visit(pointer(document, ref), path, {*visiting, ref})
        for name, child in schema.get("properties", {}).items():
            visit(child, (*path, name), visiting)
        for keyword in ("allOf", "anyOf", "oneOf"):
            for child in schema.get(keyword, ()):
                visit(child, path, visiting)

    visit(document, (), set())
    encoded = {}
    for path, values in domains.items():
        ordered = sorted(values)
        if 2 <= len(ordered) <= 32:
            digest = sha256(json.dumps(ordered, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
            encoded[path] = (digest, {value: index for index, value in enumerate(ordered)})
    return encoded


def exact_schema_numbers(value):
    if type(value) is float:
        return Decimal(str(value))
    if isinstance(value, dict):
        return {key: exact_schema_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [exact_schema_numbers(item) for item in value]
    return value


class ToolSchema:
    def __init__(self, schema, *, categorical=False, decimal_groups=None, presence_paths=None):
        self._presence_paths = () if presence_paths is None else declared_presence_paths(presence_paths)
        self._decimal_channels = {} if decimal_groups is None else decimal_channels(decimal_groups)
        if self._decimal_channels:
            self.document = exact_schema_numbers(schema)
            binding = sorted((path, unit, places) for path, (unit, places) in self._decimal_channels.items())
            self.decimal_keys = frozenset(("decimal", unit, str(places), "request", *path)
                                          for path, unit, places in binding)
            encoded = canonical_decimal_json(["rtm/decimal-schema/1", self.document, binding])
            validator = ExactDecimalValidator
            validated_document = decimal_validator_document(self.document)
        else:
            self.document = deepcopy(schema)
            self.decimal_keys = frozenset()
            encoded = json.dumps(self.document, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            validator = Draft202012Validator
            validated_document = self.document
            local_references(validated_document)
        validator.check_schema(validated_document)
        self.validator = validator(validated_document, registry=Registry())
        self._categories = string_domains(self.document) if categorical else {}
        if self._presence_paths:
            encoded = canonical_decimal_json([PRESENCE_DOMAIN, encoded, self._presence_paths])
        self.digest = sha256(encoded.encode()).hexdigest()

    @property
    def accepts_decimals(self):
        return bool(self._decimal_channels)

    @classmethod
    def from_openapi(cls, document, path, method, *, categorical=False, decimal_groups=None, presence_paths=None):
        if not document.get("openapi", "").startswith("3.1."):
            raise ValueError("Expected an OpenAPI 3.1 document.")
        body = document["paths"][path][method.lower()]["requestBody"]
        if "$ref" in body:
            body = pointer(document, body["$ref"])
        schema = body["content"]["application/json"]["schema"]
        if not isinstance(schema, dict):
            return cls(schema, categorical=categorical, decimal_groups=decimal_groups, presence_paths=presence_paths)
        components = document.get("components", {}).get("schemas", {})
        for component in components.values():
            local_references(component)
        schema = {**schema, "components": {"schemas": components}} if components else schema
        return cls(schema, categorical=categorical, decimal_groups=decimal_groups, presence_paths=presence_paths)

    @classmethod
    def from_mcp(cls, tool, *, categorical=False, decimal_groups=None, presence_paths=None):
        return cls(tool.input_schema, categorical=categorical, decimal_groups=decimal_groups, presence_paths=presence_paths)

    def measure(self, payload, *, context):
        exact = {}
        if self._decimal_channels:
            if contains_decimal(context):
                raise DecimalMeasurementError("Pre-execution context uses integer measurements.")
            exact = decimal_measurements(payload, self._decimal_channels)
        self.validator.validate(payload)
        features = dict(measurements({"request": payload, "context": context}))
        for field, value in exact.items():
            features.pop(("value", *field[3:]), None)
            features[field] = value
        for path, (domain, codes) in self._categories.items():
            value = payload
            for part in path:
                value = value.get(part) if isinstance(value, dict) else None
            if isinstance(value, str) and value in codes:
                features[("symbol", domain, "request", *path)] = codes[value]
        for path in self._presence_paths:
            features[("symbol", PRESENCE_DOMAIN, "request", *path)] = presence(payload, path)
        return features
