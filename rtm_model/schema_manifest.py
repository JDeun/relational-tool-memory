"""Load the operator-controlled schema and approved measurement grids."""

from decimal import Decimal
import json

from rtm_service.api import unique_fields
from rtm_service.memory import identifier, require, shape, text

from .qwen import PersistentRTM
from .schema_memory import SchemaRTM
from .tool_schema import ToolSchema


def instrument_catalog(value):
    shape(value, ("purpose", "channels"))
    purpose = text(value["purpose"])
    channels = value["channels"]
    require(isinstance(channels, dict) and 2 <= len(channels) <= 8, "Expected 2 to 8 registered read-only instruments.")
    return {"purpose": purpose, "channels": {identifier(name): text(description) for name, description in channels.items()}}


def load_cases(manifest, checkpoint, memory_weights, *, threads=4):
    raw = manifest.read_bytes()
    document = json.loads(raw, object_pairs_hook=unique_fields)
    shape(document, ("scopes",))
    scopes = document["scopes"]
    require(isinstance(scopes, list) and 1 <= len(scopes) <= 128, "Expected between one and 128 schema scopes.")
    if any(isinstance(entry, dict) and "decimal_measurements" in entry for entry in scopes):
        exact = json.loads(raw, object_pairs_hook=unique_fields, parse_float=Decimal)["scopes"]
        scopes = [precise if isinstance(entry, dict) and "decimal_measurements" in entry else entry
                  for entry, precise in zip(scopes, exact, strict=True)]
    prepared = {}
    for entry in scopes:
        require(isinstance(entry, dict), "Expected a scope declaration.")
        fields = ("name", "schema", "points", "compound")
        optional = tuple(key for key in ("instrumentation", "categorical", "temporal_probe_points", "bounded_forecast",
                                         "decimal_measurements")
                         if key in entry)
        shape(entry, (*fields, *optional))
        name = identifier(entry["name"])
        require(name not in prepared, "Scope names must be unique.")
        require(type(entry["compound"]) is bool, "Expected a Boolean compound setting.")
        categorical = entry.get("categorical", False)
        require(type(categorical) is bool, "Expected a Boolean categorical setting.")
        bounded = entry.get("bounded_forecast", False)
        require(type(bounded) is bool, "Expected a Boolean bounded forecast setting.")
        decimal_groups = entry.get("decimal_measurements")
        require("decimal_measurements" not in entry or isinstance(decimal_groups, list),
                "Expected declared decimal measurement groups.")
        schema = ToolSchema(entry["schema"], categorical=categorical, decimal_groups=decimal_groups)
        require(isinstance(entry["points"], list) and 1 <= len(entry["points"]) <= 128,
                "Expected between one and 128 approved points per scope.")
        points = []
        for point in entry["points"]:
            shape(point, ("payload", "context"))
            require(isinstance(point["context"], dict), "Expected a context object.")
            measurements = schema.measure(point["payload"], context=point["context"])
            require(schema.decimal_keys <= measurements.keys(), "Every approved point must measure the declared decimals.")
            points.append(measurements)
        instruments = instrument_catalog(entry["instrumentation"]) if "instrumentation" in entry else None
        temporal = entry.get("temporal_probe_points")
        if "temporal_probe_points" in entry:
            require(isinstance(temporal, list), "Expected a temporal refinement point list.")
        prepared[name] = schema, points, entry["compound"], instruments, temporal, bounded
    reader = PersistentRTM.load(checkpoint, memory_weights, scope="schema-service", threads=threads, warmup=False)
    return {name: (schema, SchemaRTM(reader, schema.digest, points, compound=compound, scope=name,
                                   instrumentation=instruments, temporal_probes=temporal, bounded_forecast=bounded))
            for name, (schema, points, compound, instruments, temporal, bounded) in prepared.items()}
