"""Extract JSON input contracts without connecting to external schema references."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from urllib.parse import unquote

from jsonschema import Draft202012Validator
from referencing import Registry

from .discovery import measurements


def local_references(schema):
    if not isinstance(schema, dict):
        return
    for keyword in ("$ref", "$dynamicRef", "$id"):
        if keyword in schema and not (isinstance(schema[keyword], str) and schema[keyword].startswith("#")):
            raise ValueError("Only document-local schema references and identifiers are supported.")
    for keyword in ("items", "contains", "additionalProperties", "unevaluatedProperties", "unevaluatedItems",
                    "propertyNames", "not", "if", "then", "else"):
        local_references(schema.get(keyword))
    for keyword in ("prefixItems", "allOf", "anyOf", "oneOf"):
        children = schema.get(keyword)
        if isinstance(children, list):
            for child in children:
                local_references(child)
    for keyword in ("$defs", "properties", "patternProperties", "dependentSchemas"):
        children = schema.get(keyword)
        if isinstance(children, dict):
            for child in children.values():
                local_references(child)


def pointer(document, ref):
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError("Expected a document-local JSON pointer.")
    value = document
    for item in unquote(ref[2:]).split("/"):
        value = value[item.replace("~1", "/").replace("~0", "~")]
    return value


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


class ToolSchema:
    def __init__(self, schema, *, categorical=False):
        self.document = deepcopy(schema)
        local_references(self.document)
        Draft202012Validator.check_schema(self.document)
        self.validator = Draft202012Validator(self.document, registry=Registry())
        self._categories = string_domains(self.document) if categorical else {}
        encoded = json.dumps(self.document, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.digest = sha256(encoded.encode()).hexdigest()

    @classmethod
    def from_openapi(cls, document, path, method, *, categorical=False):
        if not document.get("openapi", "").startswith("3.1."):
            raise ValueError("Expected an OpenAPI 3.1 document.")
        body = document["paths"][path][method.lower()]["requestBody"]
        if "$ref" in body:
            body = pointer(document, body["$ref"])
        schema = body["content"]["application/json"]["schema"]
        if not isinstance(schema, dict):
            return cls(schema, categorical=categorical)
        components = document.get("components", {}).get("schemas", {})
        for component in components.values():
            local_references(component)
        schema = {**schema, "components": {"schemas": components}} if components else schema
        return cls(schema, categorical=categorical)

    @classmethod
    def from_mcp(cls, tool, *, categorical=False):
        return cls(tool.input_schema, categorical=categorical)

    def measure(self, payload, *, context):
        self.validator.validate(payload)
        features = dict(measurements({"request": payload, "context": context}))
        for path, (domain, codes) in self._categories.items():
            value = payload
            for part in path:
                value = value.get(part) if isinstance(value, dict) else None
            if isinstance(value, str) and value in codes:
                features[("symbol", domain, "request", *path)] = codes[value]
        return features
