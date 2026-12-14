"""Reproduce cross-record citation in the existing workflow summary verifier."""

import json

from rtm_service.workflow_summary import WorkflowContract
from rtm_workflow_argument_cases import TYPES, cases


def run():
    contract = WorkflowContract(json.dumps({"schema": "rtm/workflow-summary/1", "types": TYPES}).encode())
    rows = []
    for language, index, records, messages, record, _ in cases():
        if index != 2:
            continue
        workflow = contract.request(contract.digest, language, records, messages)
        plan = {record: ["inspection copies"]}
        wrong = json.dumps({"0": {"s": "confirmed", "t": 3, "v": "5"}})
        baseline = workflow.verified_fields(wrong, plan)
        rows.append({"language": language, "wrongValueAccepted": baseline is not None})
    return {"run": 423, "reproduced": len(rows) == 4 and all(row["wrongValueAccepted"] for row in rows),
            "cases": rows, "approvedCustomerCases": 0}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
