"""Extract JSON input contracts without connecting to external schema references."""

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


class ToolSchema:
    def __init__(self, schema):
        self.document = deepcopy(schema)
        local_references(self.document)
        Draft202012Validator.check_schema(self.document)
        self.validator = Draft202012Validator(self.document, registry=Registry())
        encoded = json.dumps(self.document, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.digest = sha256(encoded.encode()).hexdigest()

    @classmethod
    def from_openapi(cls, document, path, method):
        if not document.get("openapi", "").startswith("3.1."):
            raise ValueError("Expected an OpenAPI 3.1 document.")
        body = document["paths"][path][method.lower()]["requestBody"]
        if "$ref" in body:
            body = pointer(document, body["$ref"])
        schema = body["content"]["application/json"]["schema"]
        if not isinstance(schema, dict):
            return cls(schema)
        components = document.get("components", {}).get("schemas", {})
        for component in components.values():
            local_references(component)
        return cls({**schema, "components": {"schemas": components}}) if components else cls(schema)

    @classmethod
    def from_mcp(cls, tool):
        return cls(tool.input_schema)

    def measure(self, payload, *, context):
        self.validator.validate(payload)
        return dict(measurements({"request": payload, "context": context}))
