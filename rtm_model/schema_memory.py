"""Revisioned schema discovery state connected to the trained Qwen reader."""

from dataclasses import asdict
from hashlib import sha256
import json
from threading import RLock

import torch
from torch import nn

from .discovery import Discovery, Evidence


class SchemaRTM(nn.Module):
    def __init__(self, reader, schema_digest, points, *, compound=False, scope=None):
        super().__init__()
        self.reader = reader
        self.scope = reader.scope if scope is None else scope
        self.schema_digest = schema_digest
        self.compound = compound
        self._points = tuple(dict(point) for point in points)
        keys = [tuple(sorted(point.items())) for point in self._points]
        self._point_indices = {key: i for i, key in enumerate(keys)}
        self.grid_digest = sha256(json.dumps(keys,
                                             separators=(",", ":")).encode()).hexdigest()
        self._discovery = Discovery(self._points, compound=self.compound)
        self._lock = RLock()
        self._decoder_scores = None
        self.register_buffer("agreements", torch.full((len(self._points),), -1, dtype=torch.int8), persistent=False)

    def _publish(self):
        self.agreements.copy_(self.agreements.new_tensor([value if value is not None else -1
                                                          for value in self._discovery.agreements()]))

    def observe(self, identity, point, rejected):
        with self._lock:
            self._discovery.observe(identity, Evidence(point, rejected))
            self._publish()

    def plan(self):
        with self._lock:
            return self._discovery.plan()

    def record(self, identity, check, rejected):
        with self._lock:
            self._discovery.record(identity, check, rejected)
            self._publish()

    def correct(self, identity, rejected):
        with self._lock:
            self._discovery.correct(identity, rejected)
            self._publish()

    def retract(self, identity):
        with self._lock:
            self._discovery.retract(identity)
            self._publish()

    def prewarm(self):
        with self._lock:
            if self._decoder_scores is None:
                self._decoder_scores = self.reader.decode_schema_outcomes()

    def snapshot(self):
        with self._lock:
            return {"schema": "rtm/discovered-scope/1", "scope": self.scope, "schema_sha256": self.schema_digest,
                    "grid_sha256": self.grid_digest, "weights_sha256": self.reader.weights_digest,
                    "compound": self.compound,
                    "revision": self._discovery.revision,
                    "evidence": [[key, asdict(record)] for key, record in self._discovery.evidence]}

    def restore(self, snapshot):
        binding = self.snapshot()
        fields = ("schema", "scope", "schema_sha256", "grid_sha256", "weights_sha256", "compound")
        if any(snapshot[key] != binding[key] for key in fields):
            raise ValueError("Snapshot schema, evidence grid, scope and model weights must match.")
        restored = Discovery(self._points, compound=self.compound)
        seen = set()
        for identity, fields in snapshot["evidence"]:
            if identity in seen:
                raise ValueError("Duplicate execution identity in a snapshot.")
            restored.observe(identity, Evidence(**fields))
            seen.add(identity)
        revision = snapshot["revision"]
        if type(revision) is not int or revision < restored.revision:
            raise ValueError("Invalid snapshot revision.")
        restored.revision = revision
        with self._lock:
            self._discovery = restored
            self._publish()

    def replay(self, snapshot):
        memory = SchemaRTM(self.reader, self.schema_digest, self._points, compound=self.compound, scope=self.scope)
        memory.restore(snapshot)
        return memory

    def forecast(self, points):
        with self._lock:
            selected = [int(self.agreements[i]) if type(i) is int and 0 <= i < len(self.agreements) else -1 for i in points]
            if self._decoder_scores is None and any(value >= 0 for value in selected):
                self.prewarm()
            return self._discovery.revision, [None if value < 0 else self._decoder_scores[value] for value in selected]

    def forecast_measurement(self, point):
        index = self._point_indices.get(tuple(sorted(point.items())))
        revision, (probability,) = self.forecast([index])
        return revision, probability
