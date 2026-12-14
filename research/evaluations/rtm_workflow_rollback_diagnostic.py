"""Distinguish planning and citation failures for an explicit return to an original value."""

import asyncio
from types import MethodType
import json
import sys
from time import perf_counter

from rtm_named_summary_fields import truth
from rtm_service.chat import LocalChat
from rtm_service.workflow_summary import WorkflowContract
from rtm_workflow_summary_release_holdout import TYPES, holdout
from structured_causal_discovery import DIGEST, MODEL


RESTORE = (
    "If the user explicitly reverses a previous change and reinstates the original value, cite the earlier turn "
    "that stated that original value. Do not cite a discarded intervening change. A possible return, pending "
    "approval, or a suggestion is not an explicit reinstatement."
)


class Capture(LocalChat):
    def __init__(self):
        super().__init__(MODEL, DIGEST)
        self.drafts = []

    async def _draft(self, client, messages, reply_tokens, *, schema=None):
        result = await super()._draft(client, messages, reply_tokens, schema=schema)
        self.drafts.append({"finish": result["finish_reason"], "draft": result["content"]})
        return result


async def evaluate(model, contract, sample, plan, kinds, *, amended, ambiguous):
    messages = sample[1]["messages"]
    workflow = contract.request(contract.digest, "ko", kinds, messages)
    if amended:
        original = type(workflow).citation

        def extend(self, fields):
            turns, schema = original(self, fields)
            turns[0]["content"] += " " + RESTORE
            return turns, schema

        workflow.citation = MethodType(extend, workflow)
    model.drafts.clear()
    begin = perf_counter()
    actual = await model.workflow_summary(workflow)
    seconds = perf_counter() - begin
    expected = None if ambiguous else truth(sample[2], plan)
    values = (None if actual["fields"] is None else
              {key: {field: spec["value"] for field, spec in fields.items()} for key, fields in actual["fields"].items()})
    return {"case": sample[0], "amended": amended, "passed": values == expected, "drafts": list(model.drafts),
            "returned": values, "expected": expected, "seconds": seconds}


async def main():
    declaration = {"schema": "rtm/workflow-summary/1", "types": {kind: {
        field: {"format": mode, "description": description} for field, (mode, description) in fields.items()}
        for kind, fields in TYPES.items()}}
    contract = WorkflowContract(json.dumps(declaration).encode())
    model = Capture()
    if not await model.ready():
        await model.warmup()
    by_name = {sample[0]: (sample, plan, kinds) for lang, _, sample, plan, kinds in holdout() if lang == "ko"}
    trouble = by_name["ko-release-2"]
    original, plan, kinds = trouble
    messages = [row.copy() for row in original[1]["messages"]]
    record = plan[0][0]
    messages[2]["content"] = f"{record}의 기존 변경을 취소했습니다. 처음 장소로 돌아가자는 제안이 있지만 결재 대기 중입니다."
    proposed = ("ko-proposed-rollback", {"messages": messages}, original[2], original[3])
    schedules = ((trouble, False, False), (trouble, True, False), ((proposed, plan, kinds), True, True),
                 (by_name["ko-release-3"], True, False))
    rows = []
    for (sample, plan, kinds), amended, ambiguous in schedules:
        row = await evaluate(model, contract, sample, plan, kinds, amended=amended, ambiguous=ambiguous)
        rows.append(row)
        print(row["case"], amended, row["passed"], file=sys.stderr, flush=True)
    passed = not rows[0]["passed"] and all(row["passed"] for row in rows[1:])
    print(json.dumps({"run": 337, "decision": "candidate-for-fresh-http" if passed else "no-candidate", "model_digest": DIGEST,
                      "cases": rows, "approved_customer_cases": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
