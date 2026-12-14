"""Load the operator-controlled schema and approved measurement grids."""

import json

from rtm_service.api import unique_fields
from rtm_service.memory import identifier, require, shape

from .qwen import PersistentRTM
from .schema_memory import SchemaRTM
from .tool_schema import ToolSchema


def load_cases(manifest, checkpoint, memory_weights, *, threads=4):
    document = json.loads(manifest.read_bytes(), object_pairs_hook=unique_fields)
    shape(document, ("scopes",))
    scopes = document["scopes"]
    require(isinstance(scopes, list) and 1 <= len(scopes) <= 128, "Expected between one and 128 schema scopes.")
    prepared = {}
    for entry in scopes:
        shape(entry, ("name", "schema", "points", "compound"))
        name = identifier(entry["name"])
        require(name not in prepared, "Scope names must be unique.")
        require(type(entry["compound"]) is bool, "Expected a Boolean compound setting.")
        schema = ToolSchema(entry["schema"])
        require(isinstance(entry["points"], list) and 1 <= len(entry["points"]) <= 128,
                "Expected between one and 128 approved points per scope.")
        points = []
        for point in entry["points"]:
            shape(point, ("payload", "context"))
            require(isinstance(point["context"], dict), "Expected a context object.")
            points.append(schema.measure(point["payload"], context=point["context"]))
        prepared[name] = schema, points, entry["compound"]
    reader = PersistentRTM.load(checkpoint, memory_weights, scope="schema-service", threads=threads, warmup=False)
    return {name: (schema, SchemaRTM(reader, schema.digest, points, compound=compound, scope=name))
            for name, (schema, points, compound) in prepared.items()}
