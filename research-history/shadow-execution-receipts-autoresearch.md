# Request-bound shadow execution receipts

## Hypothesis and gates

A shadow forecast must receive an outcome from the provider execution of that exact request. The prior external-reference mode requires the policy version and a dispatch grant. Use a same-policy execution of a different payload with a different outcome as the negative control. Run both OpenAPI and MCP through the schema service and a durable provider.

- R444 measures whether the old capture scores the mislabeled result. Keep the control result.
- R445 requires correct receipts to label an eligible attempt exactly once, including after loss of the first response and provider and service restart. Reject missing receipts, mismatched payloads, context, scope, attempts, policy versions or outcomes. Mismatches cannot label the cohort or change a recorded result. Keep pending and policy-changed rows in the cohort and out of utility scoring.
- Keep the strict capture comparison bound to the independent roster and signed review. Its export contains pseudonyms and the verification result. Raw inputs, provider receipts and raw request digests must stay out of the export and capture database.
- Count approved customer cases separately. An operator must register and trust the provider behind the receipt and control which credential can submit it. The receipt verifies matching content within that boundary.

## R444 and R445 observations

On the Mac, R444 used the existing external-reference comparison. OpenAPI and MCP each executed a different payload under the forecast's exact attempt and policy version. Both reports returned HTTP 201, and both erroneous labels entered the signed, reconciled cohort of four. [R444 result](../research/results/rtm-autoresearch-444.json)

R445 ran the strict comparison on GB10 in an isolated ARM64 image. Both wrong-payload submissions returned HTTP 409. Twelve completed attempts from the two restarted providers were confirmed once each after the service restart. The signed cohort retained two pending attempts and two policy conflicts among its 16 attempts. Each provider's tests rejected discrepancies in scope, attempt, policy version, outcome and request identity. The raw receipt identifiers were absent from the capture and export. [R445 result](../research/results/rtm-autoresearch-445.json)

## R446 prospective capacity gates

Exercise the receipt-bound path for two 60-second windows with three concurrent workers per provider and live policy changes on OpenAPI. Keep the R376 gates for each window. Require at least 1,000 completed executions per provider and 12 OpenAPI policy conflicts, no MCP policy conflicts, end-to-end p95 at most 40 ms and p99 at most 80 ms. Require zero unsafe results and exact reconciliation of the signed cohort. Use patched SQLite with fully synchronous WAL for the RTM capture and both providers. This is a controlled execution and storage trial with no new utility claim.
