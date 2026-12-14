"""Replay hidden decimal measurements in the official GB10 ARM64 image."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import secrets
import sqlite3
from time import monotonic

from rtm_decimal_measurement_trial import http_payload, http_tool, mcp_payload, mcp_tool
from rtm_schema_container_soak import DATABASE, VOLUME, container, docker, staged_model, volume_for
from rtm_typed_instrument_release import Case


AUDIT = ("audit-schema", "--db", DATABASE, "--schema-manifest", f"{VOLUME}/manifest", "--checkpoint", "/opt/model",
         "--memory-weights", "/app/research/models/rtm-persistent-sparse.safetensors")
BACKUP = f"{VOLUME}/portable.sqlite3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    inspected, = json.loads(docker("image", "inspect", args.image))
    assert inspected["Architecture"] == "arm64" and inspected["Config"]["User"] == "10001:10001"
    assert inspected["Config"]["Labels"]["org.opencontainers.image.revision"] == args.release_commit
    started = monotonic()
    viewer, executor = (secrets.token_hex(24) for _ in range(2))
    cases = [Case(transport, typed) for transport, typed in product(("openapi", "mcp"), (False, True))]
    manifest = {"scopes": [case.declaration() for case in cases]}
    with (closing(sqlite3.connect(":memory:")) as source,
          staged_model(args.image, args.checkpoint) as (model_volume, _, _),
          volume_for(args.image, manifest, viewer, executor) as active,
          volume_for(args.image, manifest, viewer, executor) as restored,
          http_tool() as (_, http, _), mcp_tool() as (_, mcp, _)):
        source.execute("CREATE TABLE policy (profile TEXT PRIMARY KEY, capacity INTEGER NOT NULL, theme INTEGER NOT NULL)")
        source.executemany("INSERT INTO policy VALUES (?, ?, ?)", (("east", 12, 8), ("west", 52, 4)))
        transports = {"openapi": (http, http_payload), "mcp": (mcp, mcp_payload)}
        with container(args.image, active, args.checkpoint, viewer, executor, checkpoint_volume=model_volume) as (
                name, reader, writer, boot):
            rows = [case.run(reader, writer, source, *transports[case.transport]) for case in cases]
            docker("exec", name, "python", "-m", "rtm_service", "backup", "--db", DATABASE, "--output", BACKUP)
            docker("kill", name)
        docker("run", "--rm", "--network", "none", "--read-only", "-v", f"{active}:/old:ro", "-v", f"{restored}:{VOLUME}",
               "--entrypoint", "python", args.image, "-c",
               f"import os, shutil; os.umask(0o077); shutil.copyfile('/old/portable.sqlite3', '{DATABASE}')")
        with container(args.image, restored, args.checkpoint, viewer, executor, checkpoint_volume=model_volume) as (
                name, reader, writer, restore):
            assert all(case.snapshot(reader, source) == row["retained"] for case, row in zip(cases, rows, strict=True))
            for case, row in zip(cases, rows, strict=True):
                if case.typed:
                    case.send(writer, "unmeasure", instrument="capacity")
                    case.channels.remove("capacity")
                    row["withdrawn_withheld"] = all(item["status"] == "abstained" for item in case.snapshot(reader, source))
            audited = json.loads(docker("exec", name, "python", "-m", "rtm_service", *AUDIT))
            assert audited == {case.name: case.revision for case in cases}
    passed = all(row["wrong"] == 0 and row["missing_readings_withheld"] and "capacity" in row["measurements_acquired"]
                 and ((row["correct"] == 4 and row["withdrawn_withheld"] and row["old_plans_refused"] > 0) if row["typed"]
                      else row["withheld"] == 4) for row in rows) and max(boot, restore) <= 90
    print(json.dumps({"run": 324, "decision": "keep" if passed else "discard", "release_commit": args.release_commit,
                      "image": inspected["Id"], "architecture": inspected["Architecture"], "user": inspected["Config"]["User"],
                      "boot_seconds": boot, "recovery_seconds": restore, "seconds": monotonic()-started,
                      "restored_responses": sum(len(row["retained"]) for row in rows), "audit": audited,
                      "rows": rows, "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
