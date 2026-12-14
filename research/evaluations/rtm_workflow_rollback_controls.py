"""Read the released prompt's decisions on the four pending-restoration controls."""

import asyncio
import json
import sys
from types import MethodType

from rtm_service.workflow_summary import WorkflowContract
from rtm_workflow_rollback_diagnostic import Capture, RESTORE
from rtm_workflow_summary_rollback_holdout import TYPES, holdout
from structured_causal_discovery import DIGEST


async def main():
    contract = WorkflowContract(json.dumps({"schema": "rtm/workflow-summary/1", "types": {
        kind: {field: {"format": mode, "description": description} for field, (mode, description) in fields.items()}
        for kind, fields in TYPES.items()}}).encode())
    model = Capture()
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, ambiguous, sample, _, kinds in holdout():
        if not ambiguous:
            continue
        name, payload, _, forbidden = sample
        request = contract.request(contract.digest, language, kinds, payload["messages"])
        original = type(request).citation

        def released(self, plan):
            messages, schema = original(self, plan)
            assert messages[0]["content"].endswith(" " + RESTORE)
            messages[0]["content"] = messages[0]["content"].removesuffix(" " + RESTORE)
            return messages, schema

        request.citation = MethodType(released, request)
        model.drafts.clear()
        result = await model.workflow_summary(request)
        values = [entry["value"] for row in (result["fields"] or {}).values() for entry in row.values()]
        rows.append({"case": name, "status": result["status"], "values": values, "leaked": sorted(set(values) & set(forbidden)),
                     "drafts": list(model.drafts)})
        print(name, result["status"], file=sys.stderr, flush=True)
    print(json.dumps({"run": 339, "decision": "diagnostic", "model_digest": DIGEST, "rows": rows,
                      "withheld": sum(row["status"] == "abstained" for row in rows), "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
