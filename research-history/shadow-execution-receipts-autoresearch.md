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

## Reproduction

Run R444 on `63e7086cd616dec738701d487d787e4f4e0e0471`. That revision defaults to the existing comparison. Run R445 on `4e6fc466009b02a091adb30bc873610010d23c46`, which defaults to the receipt-bound comparison. Use the fixture dependencies and the offline Qwen checkpoint described in the [GB10 image trial](gb10-guarded-image-autoresearch.md).

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" \
  python research/evaluations/rtm_schema_shadow_receipts.py \
  --checkpoint "$checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors \
  --release-commit "$(git rev-parse HEAD)"
```

R446 uses revision `89bf904676b6d0a35d4e9a2665e8c2892eda9a47` with `--load-seconds 120 --load-window-seconds 60`. This initial load trial writes to the container's temporary filesystem. The disk-backed release rehearsal applies the same per-window acceptance conditions to a private Docker volume on the GB10, with 900 seconds total and three 300-second windows. The signed roster, source logs and all provider databases share that volume. Enforce the same isolation and read-only model mount. For the disk run, build the tested RTM sources into a derivative image of the pinned SQLite WAL image used in R388.

## R446 two-minute result

Both 60-second windows passed. The full pipeline completed 14,541 OpenAPI and 16,334 MCP executions and fenced 2,039 policy changes before execution. No outcomes disagreed with the provider's policy snapshot. End-to-end p95 was 26.99 ms and p99 was 29.49 ms. The signed cohort reconciled all 32,930 attempts, including recovery and negative controls. This run used a temporary filesystem inside the isolated GB10 ARM64 image. [R446 result](../research/results/rtm-autoresearch-446.json)

## R447 disk-backed release result

The isolated GB10 ARM64 image completed 172,115 provider executions and fenced 16,553 OpenAPI policy changes across three five-minute windows. All windows passed the preregistered gates. There were zero unexpected results and zero MCP policy conflicts. End-to-end p95 was 34.93 ms and p99 was 38.29 ms. The full register of 188,684 attempts reconciled with both signatures. Twelve previously completed receipts were recovered once each after restarting the providers and service. [R447 result](../research/results/rtm-autoresearch-447.json)

| Window | OpenAPI completed | MCP completed | OpenAPI policy conflicts | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–5 min | 27,066 | 30,363 | 5,517 | 34.84 ms | 38.08 ms |
| 5–10 min | 26,906 | 30,212 | 5,529 | 35.02 ms | 38.36 ms |
| 10–15 min | 27,121 | 30,447 | 5,507 | 34.93 ms | 38.38 ms |

Rebuild from the release commit and the pinned `rtm:release-385-wal` base. Copy the checkout's `rtm_service`, `rtm_model`, and `research/runtime` over the corresponding `/app` directories. Supply evaluation code and fixtures read-only. Set `TMPDIR` to a mounted Docker volume writable by UID 10001, and pass `--load-seconds 900 --load-window-seconds 300` to the receipt trial. The result records the built image, its base digest and the exact source revision. The separate equal-evidence forecast comparison recorded its failure to clear the Brier gain threshold. [R448 decision](receipt-backed-paired-utility-autoresearch.md#r448-result-and-decision)
