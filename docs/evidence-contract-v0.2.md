# RTM evidence & scope contract v0.2 — 제한적 참조 명세

2026-11-28. [#10](https://github.com/JDeun/relational-tool-memory/issues/10), [개념 기준선](concept-freeze-v0.3.md), [논리 v0.1](logical-design-v0.1.md), [감사](design-traceability-v0.1.md)의 후속. v0.1을 보존하며 evidence/scope 부분만 구체화한다. 아래는 제안된 V0 연구 계약이며 사용자의 과거 명시적 합의나 생산 시스템 구현으로 소급하지 않는다.

## 1. 지식 객체와 사건

| 객체 | 계약 |
| --- | --- |
| Source / Declaration | source namespace, source version, tool spec hash, 관측 가능한 기능·단위·입출력·범위 및 명세가 알려진 시각. 명세가 관측 결과를 덮지 않음 |
| Observation revision | immutable revision_id, logical observation_id, source namespace/id, observed_at, valid_from/valid_to, scope(tool, version, environment, publicly described function), attempt group, 관측 전 입력/마스크, 실제 응답/상태/측정값 및 raw hash |
| Assessment revision | 독립 entity/revision_id, 정확한 observation revision reference, evaluator/version, available time, 판정/신뢰도 및 근거. 원 관측과 별개 |
| Hypothesis revision | 독립 ID, 제안자/버전, predicate/scope, 지지/상충 관측 및 가정 집합, 상태(unknown/candidate/accepted/rejected 등). 학습 target 또는 환경 관측으로 자동 승격하지 않음 |
| Prediction | query 입력·결정 시점·snapshot seq·scope policy/version·model/encoder/feature hash, 관측 전 분포, 사용한 근거 및 파생 상태. 예측 뒤 수정 금지 |

각 record key는 (kind, logical entity_id)다. revision_id는 전역 고유하고 immutable하다. 독립 관측이지만 같은 호출 재시도라면 서로 다른 revision/entity ID 및 같은 namespace-qualified attempt group을 가진다. 완전히 동일한 수집 receipt 재전송은 같은 event ID로 멱등 처리한다. group을 알 수 없으면 unknown으로 표시하고 초기 group-normalized 비교에서는 적격 근거에서 제외/격리한다. 임의로 independent singleton으로 세지 않는다. 실제 독립성은 그룹화만으로 증명되지 않는다.

raw payload와 feature/assignment는 서로 다른 객체다. 참조 코드는 이미 추출된 합성 벡터와 할당을 Observation에 함께 넣어 테스트하므로 raw ingestion·hash 검증·실제 encoder를 구현한 것은 아니다.

## 2. append-only state machine

단일 authoritative commit log의 event는 (event_id, seq, committed_at, op, target_revision?, replacement?, reason?, source)다. seq는 1부터 연속 증가하고 committed_at은 비감소한다. committed_at은 원시 관측/평가가 실제 시스템에 제공되어 기록된 시간보다 빠를 수 없다. 지연/동시 수집은 commit 시각과 순서로 정렬한다. record의 observed_at은 실제 관측 시점이며, source의 applicability interval은 예측에 사용 가능한 지식의 유효 범위다. 둘은 동일할 필요가 없다.

- ADD: 새로운 entity와 revision만 허용. 이미 철회된 entity를 암묵적으로 재활성화하지 않음.
- CORRECT: 현재 활성인 target_revision을 명시하고 같은 entity/kind의 새 revision을 원자적으로 활성화. 사유 필수, 이전 revision은 archive 유지. 그룹/범위/값을 정정하면 기존·신규 기여 양쪽을 갱신.
- RETRACT: 활성 target_revision을 비활성화하고 사유를 남김. 물리적 삭제가 아님. 새 revision 없이 복구하는 연산은 V0에서 제외.
- 같은 event_id/seq/time/내용의 정확한 재전송은 멱등. ID 재사용/다른 내용 충돌, 오래된 target의 재정정, 없는 target, 누락 seq는 거부하고 원 상태를 유지.
- Assessment는 특정 raw revision만 대상으로 한다. raw가 교체/철회되면 그 assessment는 역사 기록에 남지만 새 raw의 평가 근거가 아니다. 다른 raw에 대한 평가를 별도로 추가한다. 이 참조 경로는 raw observation만 예측용 집계에 사용한다. assessment-to-feature 선택 및 다중 evaluator 충돌 해소는 다음 명세의 과제다.
- 새로운 반례 ADD는 이전 관측을 보존한다. 가설을 철회하거나 새 해석을 채택하는 것과 raw observation이 잘못되어 CORRECT하는 것은 다르다.

운영 구현은 유효하지 않은 event를 append 전에 검증하고, snapshot publication의 원자성 및 동시 작성 lease를 보장해야 한다. 이번 참조는 단일 순서 log의 replay에서 오류를 거부하며 실제 트랜잭션·동시성·내구성을 검증하지 않았다.

## 3. 정보 가용성과 역사 재현

온라인 prediction은 decision time t와 그 순간 읽을 수 있었던 **마지막 commit seq c**를 함께 고정한다. 단순히 observed_at≤t인 모든 기록을 모으면 안 된다. 동일 시각의 두 사건도 seq가 다르면 다른 snapshot이다. cutoff c의 committed_at≤t가 필수. 과거 예측을 재현할 때 저장된 c와 model/policy/feature version을 사용한다. 뒤늦게 정정된 데이터를 과거로 소급해 넣는 retrospective analysis는 별도의 모드이며 V0 prequential evaluation에 섞지 않는다.

예: 시각 10에 실패 값 0을 commit(1), 시각 20에 값 1로 정정(2). 시각 15의 예측에는 snapshot 1만 가능하고, 시각 20 이후 snapshot 2는 값 1을 본다. 원본 시각은 그대로 유지될 수 있다. 동시간에 commit된 다른 사건은 저장된 seq로 구분한다.

## 4. 공동 evidence admissibility

query q는 공개 정보 및 관측 가능한 현재 조건, t와 snapshot c, target scope, policy version을 갖는다. policy는 query 이전에 결정되며 당시 이용 가능했던 동일 버전으로 복원되어야 한다. policy의 정의/해시를 보존하며, 결과를 본 뒤 bridge를 등록하거나 테스트 family의 숨은 oracle ID를 사용하면 안 된다.

q의 적격 근거 A(q,c)는 active raw observations 중 observed_at≤t 및 valid_from≤t<valid_to(종료 없음 허용), scope 조건을 충족하는 것만 포함한다.

- exact: tool/version/environment/public function 일치.
- transfer: exact 또는 명시적으로 선언된 방향성 있는 source-scope → target-scope 호환 bridge. 역방향이나 추이적 관계를 자동 추론하지 않는다. 공개 descriptor 및 사전 결정된 정보만 사용한다.
- unknown/missing/incompatible scope는 wildcard가 아니다. unknown query는 V0 reference에서는 거부하고, 상위 predictor에서 정보 부족으로 기권할 수 있다.
- E의 retrieval 및 R의 모든 contributor는 같은 적격성 정책을 적용한다. 과거 버전의 R 전역 평균을 미리 구성해 현재 슬롯만 선택하는 방법은 불충분하다.
- group 분모, 검색 인덱스, cache, derived feature도 동일 A를 기준으로 구성한다. scope별 preaggregation을 쓰려면 직접 합 oracle과 같다는 검증이 필요하다. cache key에는 c, time/validity bucket, query scope, policy hash, group rule, encoder/assignment hash가 포함되어야 한다.

## 5. 현재 참조 구현과 검증 범위

[참조 코드](../research/reference/evidence-contract-v0.2.mjs)와 [기록](../research/results/evidence-contract-v0.2.json)은 합성 데이터로 ADD/CORRECT/RETRACT, 충돌/중복·시간·scope, 방향성 bridge, observation과 다른 record kind의 구분 및 group/replay를 확인한다. 다음 명령은 standalone 재실행 방법이다.

```sh
node research/reference/evidence-contract-v0.2.mjs
```

검증을 실행한 환경은 V8 JavaScript isolate이며 위 Node wrapper 자체와 GitHub CI는 독립 실행하지 않았다. 32개 테스트가 통과했고 randomized 2,000개 transition 검증은 [수학 계약](relation-revision-v0.2.md)에 기록했다. 테스트는 단순 fixture와 seed 고정 finite number를 사용한다.

남은 것: 실제 source namespace/immutable payload hash/권한, 전체 schema validation, assessment 선택과 evaluator conflict, policy history 저장 및 당시의 가용성 검증, raw→feature 정보 경계·누수, atomic publication과 CI. 이들은 코드의 통과 범위 밖이다. P10/P15/P16/P19의 능동 실험·인과 구조·불확실성은 별도 문제다. #10의 기본 계약은 구체화했으나 전체 schema 및 모든 경계 검증 전까지 이슈를 열어 둔다.
