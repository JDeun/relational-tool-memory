# RTM v0.2 정보 가용성과 공통 적격성 — 수학/논리 연결 계약

2026-11-28. [M3-G01/G05](m3-exit-gate.md), [#10](https://github.com/JDeun/relational-tool-memory/issues/10), [#12](https://github.com/JDeun/relational-tool-memory/issues/12). [수학 v0.2](mathematical-design-v0.2.md) §1–4의 보충 명세이며 기존 [통계 integrated Ledger](integrated-memory-v0.1.md)의 exact baseline은 보존한다. M3 내부의 계약 witness이고 실제 데이터셋 생성·학습·효용 실험은 아니다.

## 1. 기존 계약의 두 결함

1. 기존 integrated Ledger는 observation ADD 시 과거 captureSeq, descriptor 및 context를 함께 받는다. 당시 descriptor의 존재를 확인하지만 context 자체가 결과보다 먼저 고정됐음을 강제하지 않는다. 새로운 참조는 별도의 immutable capture를 먼저 commit한 뒤 observation은 그 capture만 참조한다.
2. exact descriptor/context 일치 필터를 공통 $A_q$로 사용하면 미경험 feature 조합은 관계 memory에 도달하기 전에 모두 사라질 수 있다. hard information admissibility와 모델의 learned addressing/exact statistical matching을 구별한다.

기존 수학 v0.2 §1.1의 넓은 scope 원칙을 실제 E.replay 기반의 단일 append-only log에 연결한다. 기존 Ledger를 운영 시스템으로 이전하거나 두 로그를 자동 병합하는 것은 아니다.

## 2. Capture 및 시간의 정의

모든 사건은 단일 authoritative sequence $s$와 monotone commit time $t_s$를 가진다. Namespaced ID는 두 요소의 canonical tuple로 구분한다. registry와 capture는 immutable ADD이며, 이름을 재사용해 새 내용을 덮어쓰지 않는다. 동일 receipt/content는 idempotent; 충돌이나 invalid event는 publish 전 replay로 거부한다.

| registry | 데이터 및 제약 |
| --- | --- |
| Descriptor | namespaced tool/version/environment, 5개 공개 feature. 동일 scope의 중복 정의 거부 |
| Policy | 사전에 선언한 허용 operation 집합. 다른 tool의 정보 열람 범위이지 실행 권한/기능 동일성 증명이 아님 |
| Prior | frozen positive 5-class distribution, min coordinate 0.01 |
| Partition manifest | train/validation/test의 서로 다른 capture ID를 capture 전에 선언; vocabFit은 train의 비어 있지 않은 부분집합 |
| Vocabulary | manifest의 모든 vocabFit capture에 있는 공개 pre-action feature만 사용. 정렬된 field별 category 목록, fit capture revision의 출처 저장 |
| Capture | immutable ID, manifest/descriptor revision, namespace-qualified group/episode, 관측 전 context 및 decision registry refs. fit-only capture는 decision refs 없음 |

capture의 sequence $c_q$와 시각 $t_q$를 query decision으로 삼는다. descriptor/policy/prior/vocabulary는 해당 capture 전에 commit되어야 한다. decision capture는 자기 manifest와 일치하는 vocabulary를 참조한다. 지원 observation은 이미 존재하는 capture를 참조하여 $t^{obs}\ge t^{capture}$ 및 $t^{obs}\le t^{commit}$을 만족한다. observation ADD에 context, family, evaluator label, 숨은 원인 등의 임의 추가 필드를 허용하지 않는다. 결과의 논리적 ID는 capture ID에 연결하고 한 capture에 하나의 observation entity만 허용한다. retry는 새 capture를 사용하며 같은 group에 속할 수 있다.

CORRECT는 관측 결과 status, validity interval, group에만 허용하고 immutable capture를 바꾸지 않는다. 원래 source input의 정정은 이 제한적 reference에서 거부되며 별도 provenance 계약이 필요하다. RETRACT는 active에서 제외하되 archive를 보존한다. 원래 시점의 예측에 새 revision을 소급 적용하지 않는다.

이것은 log의 trusted boundary 안에서의 순서·schema·계보 보장이다. capture producer가 실제 실행 전 상태를 진실하게 기록했다는 외부 source authenticity, 원시 payload hash/signature, 신뢰 시계, 디스크 지속성, 다중 writer transaction은 구현하지 않았다.

## 3. 정보집합과 공통 $A_q$

각 query는 다음 결정적 함수로 구성한다.

$$
q=\operatorname{Capture}(L_{1:c_q}),\qquad
A_q=\{r\in\operatorname{Active}(L_{1:c_q}):B(q,r)=1\}.
$$

$B$는 아래 모든 조건의 conjunction이다.

- active observation revision이고 해당 observation의 immutable capture가 존재하며 chronology가 일치한다.
- 같은 partition manifest에 속한 train observation 또는 같은 held-out split에서 **decision capture 전에 명시된 support capture**의 observation이다. test는 validation label을 자동으로 읽지 않는다. support ref가 있는 것만으로 미commit 결과를 사용할 수 없다.
- query 자체의 observation, 동일 namespaced episode 또는 query group에 속하는 observation은 제외한다. group은 현재 cutoff의 정정된 support group을 사용한다. 이는 isolated-query V0의 의도적인 제한이며 순차적인 동일 episode 학습은 별도 계약이다.
- 유효 시점은 $t^{obs}\le t_q$ 및 $t^{-}\le t_q<t^{+}$ (open end 허용). 기록 시점은 prefix로 제한한다.
- environment, protocol, schemaClass가 일치하며 필수 scope(operation, protocol, schemaClass) category는 query와 support 양쪽에서 known이다. 같은 canonical tool이면 version과 operation도 일치해야 한다.
- 서로 다른 tool이면 policy에 양쪽 operation이 허용되어야 한다. 다른 unit, context, action shape는 허용한다. 동일 schemaClass/protocol 및 공개 operation 호환 목록은 이 reference의 보수적 source 범위이며 실제 transfer validity의 가정이다.

동일 $A_q$를 모든 대조군에 제공한다. 그 안에서 정확 조건 매칭 baseline의 subset은

$$
X_q=\{i\in A_q:\ \forall j,\ x_{ij}=x_{qj},\ m_{ij}=m_{qj}=1\}.
$$

$X_q$와 $A_q$를 혼동하지 않는다. $X_q=\emptyset$인데 $A_q\ne\emptyset$인 경우가 있어야 조합 전이를 반증 가능한 문제로 만들 수 있다. E/R, generic pool, marginal/interaction count는 동일 원본 근거 후보 안에서 자기 구조에 맞게 조회한다. 모델이 사용할 정보의 출처는 같고 실제로 읽는 feature/요약 형태가 다른 것이다.

Vocab encoding은 field별 MISSING=0, OOV=1, known category는 sorted train vocab index+2. query의 9개 feature 중 하나라도 missing/OOV이면 ready=false이고 neural E/R branch는 0으로 차단한다. support의 필수 scope 외 missing/OOV는 각 pair mask에서 제외한다. 모든 query/view의 후보 행 수가 256을 넘으면 거부하고 조용히 잘라내지 않는다.

## 4. 학습 목표와 과거 예측의 분리

vocabFit capture와 모델 fitting에 쓰는 train decision capture를 구분한다. vocabulary를 만들려면 전체 train decision label이 먼저 필요하다는 순환 의존을 만들지 않는다.

모델 학습의 query 입력과 support는 각 decision prefix $c_j$에서만 복원한다. label은 별도로 기록된 training-label cutoff $c_{\rm label}$의 active observation revision에서 읽는다. label이 null인 실제 observation은 missing으로 보존하며, 아직 observation 자체가 없는 train capture는 전체 batch 구성 오류이다. 학습 대상은 manifest에서 사전에 명시한 **모든 non-fit train decision**이며 임의 일부를 선택하지 않는다.

reference의 trainingBatch는 같은 manifest의 validation/test capture가 이미 존재하는 label cutoff를 거부한다. 이후 정정된 label로 batch를 재정의하려면 다른 label-cutoff를 가진 새로운 fitting 계약이 필요하다. 고정한 과거 cutoff의 batch와 feature/support는 변하지 않는다. outcome 이후에 현재 query의 $y_j$를 target으로 사용하는 것은 감독학습이며 자기 outcome을 support/query feature에 넣는 것과 구분한다.

다만 현재 witness는 단일 학습 snapshot ID를 model weights와 cryptographically seal하는 전체 훈련 시스템이 아니다. train source가 held-out 기간에 새 관측으로 늘어나지 않는다는 정책, memory-only correction scenario와 parameter refit의 경계, 전체 family/template/episode partition 감사, target-support raw call 및 group budget은 #10/#12의 남은 계약이다. 현재 참조는 split ID의 선행 선언과 같은 query의 episode/group exclusion을 확인하지만 manifest가 실제 가족/템플릿 provenance에 맞게 작성되었는지는 독립 검증하지 않는다. 외부에서 온 임의 tensor의 진위도 vectorForward 자체가 보증하지 않는다. 안전한 witness path는 Ledger의 infer(queryRef,params)로 직접 계산한 view를 사용한다.

## 5. 불변성의 형식적 논증

동일 query capture $q$와 append-only log 두 개 $L,L'$이 prefix $c_q$까지 동일하다고 하자. replay, immutable registry lookup, group/episode exclusion, validity/scope policy, sorted encoding은 모두 해당 prefix와 capture로 결정된다. 따라서

$$
L_{1:c_q}=L'_{1:c_q}
\quad\Longrightarrow\quad
A_q(L)=A_q(L'),\qquad x_q(L)=x_q(L').
$$

정해진 순서의 canonical view identity와 고정 파라미터의 deterministic forward도 동일하다. query 이후 추가/정정/철회된 event는 새로운 query의 정보집합만 변경할 수 있다. source가 거짓이거나 기존 prefix를 몰래 변경할 수 있다면 이 정리의 가정이 무너진다. canonical view identity는 내용 동등성 비교용 문자열이며 보안 서명이나 암호학적 provenance 보장이 아니다.

## 6. 실행 검증

[math-admission witness](../research/reference/math-admission-v0.2.mjs)는 기존 [evidence replay](../research/reference/evidence-contract-v0.2.mjs)를 직접 import하고, 실제 [vector-forward](../research/reference/math-backward-v0.2.mjs)를 호출한다. 기존 통계 integrated-memory 파일은 변경하지 않았다. backward witness의 기존 함수 본체는 변경하지 않고 ESM export와 CLI guard만 추가했다.

- exact 비교용 fixture: common eligible rows 5, exact tuple rows 1, missing feature를 가진 support 2. 다른 tool/version/scope에 대한 경계 및 same group/episode exclusion 확인.
- 별도 query의 exact match가 0이어도 nonempty common view와 실제 positive pair mass가 생기는지 확인. 이는 조합 전이 **가능한 입력 계약**의 검증이지 정확도 향상의 증거가 아니다.
- 동일 조건과 동일 적격 logical support를 갖는 새 capture에서 한 관측 status만 정정한 경우, 고정 fixture parameter의 확률 최대 절대 변화 0.00011824755342321192. 새 evidence가 predict에 연결됐음을 검증했으며 정답/효용 개선은 측정하지 않았다.
- 미래 registry, delayed commit, validity expiration, held-out implicit support, same-time seq, capture/label 분리, receipt retry, vocabulary와 snapshot 복제 변조 방지를 확인했다.
- 첫 개발 fixture의 registry ID가 예약된 unknown을 사용해 9개 test가 실패했다. ID를 고치고 fit/query 및 held-out/label cutoff 계약을 보완한 뒤 최종 16/16 test groups를 통과했다. 수학적 표현력 witness까지 포함된 [결과 JSON](../research/results/math-admission-v0.2.json)을 보존한다.

현재 실제 tensor 경로는 9개 field마다 vocab size 4인 full-shape mathematical fixture이다. 다른 vocab 크기는 명세의 parameter formula로 정의되어 있지만 이 executable witness에서는 shape mismatch로 거부한다. production log, 실제 raw source authenticity, arbitrary vocabulary tensors, global split/call budgets, frozen training artifact 및 학습 실험은 완료되지 않았다. G01의 핵심 logical-to-math 경로가 확보됐으나 이 범위를 넘는 요구는 열린 상태로 유지한다.


## 독립 Node CI 후속 확인

[GitHub Actions run 46116019172](https://github.com/JDeun/relational-tool-memory/actions/runs/46116019172), 검증 대상 commit `16417d79875dbb4406706e4913263b26b0afa266`, job `140889935121`: completed/success. 기존 7개 검증 step과 신규 Mathematical admission and relational expressivity가 모두 success임을 job metadata로 확인했다. [CI 기록](../research/results/math-admission-v0.2-ci.json). 최초 V8 실행 JSON은 유지한다. 이는 같은 수학 witness의 독립 실행 성공이며 실제 source authenticity, 학습·효용·신규성 또는 M3 전체 완료 증거가 아니다.
