# RTM 통합 메모리 참조 v0.1

2026-11-28. [#10](https://github.com/JDeun/relational-tool-memory/issues/10)–[#12](https://github.com/JDeun/relational-tool-memory/issues/12)의 후속. [evidence v0.2](evidence-contract-v0.2.md), [relation revision v0.2](relation-revision-v0.2.md), [functional transfer v0.1](functional-transfer-v0.1.md)을 단일 실행 경로로 연결한다. 개념 기준선 v0.3은 보존한다. **학습 가능한 RTM 모델이 아니라 제한된 합성 통계 baseline 및 계약 witness**다.

## 1. 결합 방식

```mermaid
flowchart LR
  A["Append-only event log"] --> B["Replay at captured sequence"]
  B --> C["Active observation revisions"]
  B --> D["Descriptor, policy, prior registry"]
  C --> E["Eligible observations"]
  D --> E
  E --> F["Group-normalized outcome counts"]
  F --> G["Smoothed outcome distribution"]
  G --> H["Abstention / expected utility ranking"]
  E --> I["Old/new group delta vs full recomputation"]
  I --> G
```

새 [Ledger](../research/reference/integrated-memory-v0.1.mjs)는 기존 evidence 모듈의 replay/aggregate/deltaUpdate와 outcome 모듈의 predict/select/utility를 직접 import한다. 기존 두 파일은 함수 본체와 테스트 fixture를 수정하지 않고 export 및 CLI 실행 가드만 추가했다. 원본 버전은 [이전 커밋](https://github.com/JDeun/relational-tool-memory/tree/35fbcdbc3ae979917c5ee48cf968abc515a76c33)에 남아 있다.

관측을 포함한 모든 상태는 authoritative single-writer log prefix에서 재생성한다. 외부에서 구성한 active snapshot, descriptor, policy 또는 prior 객체를 예측 함수에 직접 전달할 수 없다. 단, 합성 이벤트를 작성하는 주체가 실제 외부 시스템을 올바르게 관측했는지는 아직 신뢰 가정이다.

## 2. 사건 및 registry

| 객체 | 현재 계약 |
| --- | --- |
| event | namespace, receipt, commit at, op, kind, logical id, revision/target, payload, reason. Ledger가 seq와 availableSeq/At을 지정 |
| registry declaration | descriptor / policy / prior. 동일 namespace/id는 immutable. 변경은 별도 새 registry version ADD |
| descriptor | canonical namespaced tool, version, environment, 공개 descriptor. 같은 tool/version/environment에 두 descriptor를 허용하지 않음 |
| observation | immutable logical id/revision, descriptor ref와 captureSeq/decisionAt, observedAt, validity window, group/episode, pre-context, observed status |
| assessment | 정확한 raw observation revision을 참조. 서로 다른 평가를 독립 저장. raw outcome 집계에는 들어가지 않음 |
| hypothesis | 별도 statement revision. 환경 관측이나 causal label로 승격하지 않음 |

- namespace-qualified logical ID, revision, receipt, tool 및 retry group으로 서로 다른 출처의 동일 local ID를 분리한다. environment는 현재 합성 환경에서 전역 정규화된 ID라고 가정한다.
- 동일 receipt/내용은 멱등, 내용 충돌 및 revision 재사용은 거부한다. 후보 로그 전체를 replay/검증한 뒤에만 append하므로 단일 실행 객체 내 실패 시 기존 상태가 보존된다.
- 관측의 descriptor는 실행 이전 captureSeq에 존재해야 하며 capture commit time ≤ decisionAt ≤ observedAt ≤ observation commit time이어야 한다. descriptor 및 query의 허용 feature를 검사하며 숨은 label, goal, root-cause 등의 추가 필드를 거부한다.
- CORRECT는 raw status, 유효 구간 또는 group 정정만 허용하는 제한적 계약이다. 과거의 실행 전 context, capture, descriptor, episode 및 observation identity는 변경하지 않는다. 다른 source/feature provenance의 정정은 후속 계약으로 남긴다.
- 평가자 충돌은 개별 assessment로 보존하되 원 관측을 수정하지 않는다. assessment를 활용한 품질/신뢰도 판정 또는 경쟁 가설 비교는 미구현이다.
- RETRACT는 active에서 제외하지만 archive에서 삭제하지 않는다. query가 관측 logical id와 같은 경우 자기 결과 포함을 거부하며 정정 후 revision이 바뀌어도 유지한다.

현재 로그는 메모리 내 private state, append 전 검증, 복사본 snapshot을 사용한다. 지속 저장, 재시작/복구, 원본 payload hash, source 인증, multi-writer transaction, 실제 외부 호출의 pre-context 생성 시점 증명은 제공하지 않는다. 동일 seq/time의 사실성과 causality는 caller가 올바른 capture를 기록했다는 전제를 가진다.

## 3. 예측과 증분 대조

예측 요청은 namespace, queryId, decision time, cutoff, descriptorRef, policyRef, priorRef, context만 갖는다. 해당 cutoff에서 레지스트리의 모든 ref가 존재해야 한다. 과거 query를 다시 실행할 때 저장된 cutoff/ref를 사용하며, 최신 version을 암묵적으로 선택하지 않는다.

outcome 모듈이 판정한 적격 revision 집합을 유일한 집계 입력으로 사용한다. 각 관측을 five-class one-hot + missing indicator인 6차원 value, assignment=[1]로 변환한다. 원래 v0.2 group contribution의 mass를 더해 집계 상태는 7차원이다. 기존 통계 predictor와 같은 full group denominator를 유지한다.

비교 연산은 두 query의 이전/현재 eligible rows로 기존 group delta를 계산하고, 현재 전체 재계산 및 outcome predictor의 결과와 대조한다.

- old group contribution을 빼고 new group contribution을 더한다.
- group member 이동, validity window 경과, 정책 변경, 새로운 prior 및 scope 변경이 있는 경우에도 새 적격 집합/분포로 재계산한다.
- 전체 계산으로 검증한 상태를 기준으로 delta counts와 smoothed distribution을 비교한다. old/new 전체 조회 및 scan을 수행하므로 실제 cache 최적화, 속도 개선 또는 대규모 streaming을 구현했다고 주장하지 않는다.
- 이 경로의 적격 집합은 기존 outcome predictor에서 나온 ref를 공유한다. 집계 비교는 eligibility 자체의 완전 독립 oracle이 아니다. 직접 손계산 결과 및 boundary fixture를 별도로 검증한다.

## 4. 행동 순위

동일 decision time, snapshot sequence, policyRef, priorRef로 후보 행동을 비교한다. action/context/descriptor에 따라 다른 결과 분포를 가질 수 있다. 동일한 후보 분포 집합에 utility만 바꾸면 순위가 변경될 수 있지만 분포는 변경되지 않는다. 모든 후보가 기권하면 winner=null이다. 실제 API 실행 또는 다단계 RL 정책은 포함하지 않는다.

## 5. 실행 검증

[결과 JSON](../research/results/integrated-memory-v0.1.json), [별도 공개 API 테스트](../research/reference/integrated-memory.test.mjs).

| 검사 | 실제 실행 결과 |
| --- | ---: |
| 기존 evidence fixture 재실행 | 32/32 |
| 기존 outcome fixture 재실행 | 47/47 |
| 통합 fixture | 28/28 |
| 별도 hand-calculated public API fixture | 4/4 |
| seeded 통합 상태 전이 | 240 |
| 최대 count/mass 절대 오차 | 8.881784197001252e-16 |
| 최대 probability 절대 오차 | 1.1102230246251565e-16 |

통합 fixture는 원본 모듈의 테스트를 하나의 회귀 확인으로도 실행하므로 숫자를 독립 고유 테스트 수로 합산하지 않는다. 240개의 상태 전이는 단일 고정 PRNG stream의 한 합성 로그로 검증했다. 이전 2,000회 relation test는 별도로 다시 실행했다.

실제 GitHub에서 읽은 기존 JS 모듈 본체 및 통합 소스를 V8에서 실행했다(ES module import/CLI wrapper 대신 동일 함수 binding). 별도 node:test 소스도 V8 assertion adapter로 검증했다. 로컬 Node 22.16.0은 존재하지만 GitHub raw host DNS 실패로 파일을 내려받지 못했다. **standalone Node CLI, ESM import, node:test 및 CI 결과는 이 JSON에서 통과로 주장하지 않는다.** 별도 CI를 통해 재검증해야 한다.

재실행 명령:

```sh
node research/reference/evidence-contract-v0.2.mjs
node research/reference/outcome-transfer-v0.1.mjs
node research/reference/integrated-memory-v0.1.mjs
node --test research/reference/integrated-memory.test.mjs
```

## 6. 종료 관문

#10: authoritative snapshot + registry, source identity, capture chronology 및 in-memory atomic validation의 통합 계약을 확보. 실제 raw/source/feature provenance, 지속성/동시성, assessment conflict resolution은 여전히 남음.

#11: categorical group delta와 outcome 재구성의 일치, scope·time·group·prior 변경의 witness를 확보. independent Node/CI 및 정밀도/large-scale/cache 성능, learned assignment/feature 검증은 남음.

#12: snapshot에서 outcome/utility/abstention 연결 및 다행동 목표별 순위 반전 fixture 확보. 실제 split generator, canonical family/template/episode, call-budget enforcement, empirical calibration 및 transfer, P15/P16 인과 가설/구조는 남음.

#13/M4: generator/preregistration와 강한 grouped statistics/retrieval/generic pooling 비교 설계가 다음 작업이다. 연구 효과를 입증하는 실험은 시작하지 않았다. 통합 연산을 검증했다는 사실로 이전 문헌 감사나 신규성 관문을 완료하지 않는다.

## 7. 독립 CI 실행 후속 확인

[GitHub Actions run 46113643278](https://github.com/JDeun/relational-tool-memory/actions/runs/46113643278), 검증 대상 commit `16f595ff7f2c4cf736f6af836af2365d5fc35965`, job 140882484166 (reference): completed/success. Node 22 setup, Evidence and relation contract, Outcome and transfer contract, Integrated reference, Independent public API fixtures가 모두 completed/success임을 Actions job 응답에서 확인했다. §5의 최초 V8 결과 JSON은 역사적 기록으로 변경하지 않는다. 이 후속 확인은 동일 코드의 standalone Node ESM/CLI 및 node:test 통과 증거이며, 별도의 모델 학습/성능 실험은 아니다.
