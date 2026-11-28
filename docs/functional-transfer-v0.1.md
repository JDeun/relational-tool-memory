# RTM 기능적 전이·결과 예측 계약 v0.1

2026-11-28. [#12](https://github.com/JDeun/relational-tool-memory/issues/12), [개념 v0.3](concept-freeze-v0.3.md)의 P08, P09, P13~P15, P19~P23. [evidence v0.2](evidence-contract-v0.2.md) 및 [relation revision v0.2](relation-revision-v0.2.md) 위에 제안하는 **모델 독립의 결과 예측/평가 계약**이다. 기존 개념과 알고리즘 후보를 덮어쓰지 않는다. 원문 T21/T31/T37의 사용자 발상에서 출발하되 아래 feature·prior·기권 규칙은 이번 작업의 신규 설계 후보이다.

## 1. 기능에 의한 전이가 성립할 조건

사용자의 T21 사고실험(망치에서 야구 방망이로의 전이)은 개별 객체 ID의 경험을 그대로 복제하는 문제가 아니다. 두 도구의 공개적으로 관측 가능한 기능·속성·행동·환경과 결과의 관계가 공통 구조를 가질 가능성을 이용한다. 공통 설명은 공통 실제 동작을 보장하지 않는다. 보이지 않는 제약·환경 차이가 있으면 일반화는 실패할 수 있다.

예측 query는 q=(x,a,scope,t,c)이다. x에는 **행동 전에 사용 가능한** 공개 도구 명세와 환경 관측, missing mask만 들어간다. a는 요청 형태 및 실행 전 인자 특징. t는 decision time, c는 당시 관측 가능했던 마지막 commit sequence이다.

| 정보 | 기능 예측에 사용 | 제한 |
| --- | --- | --- |
| tool/version/environment ID | 적용 범위 및 history 조회 | 예측/assignment의 정답 암기용 feature가 아님 |
| 공개 descriptor | operation, inputUnit, outputUnit, protocol, schemaClass | synthetic v0.1의 고정 어휘·feature 후보; 실제 도구 의미 자동 추출은 후속 |
| 관측 전 조건/행동 | auth, network, inputBand, actionShape, missing mask | 실제 숨은 인증/네트워크 원인이 아니라 사전에 관측 가능한 값 |
| 실제 응답/상태 | 과거 observation의 value/target에만 사용 | query outcome, 사후 지연/비용 및 평가를 query feature에 넣지 않음 |
| family/template/episode/ground truth | 평가자의 분할 및 채점에만 사용 | predictor, selector, bridge 및 prior 생성 입력에서 제외 |
| Goal/utility/reward | 결과 예측 이후 의사결정에만 사용 | 동일 q와 기억에서 목표만 바꾸어 p가 바뀌지 않아야 함 |

문자열 whitelist만으로 의미 누수를 방지할 수는 없다. 공개 descriptor가 실제로 query 실행 전 존재했다는 source·feature-extraction provenance가 필요하다. 이번 참조는 손으로 만든 합성 descriptor를 신뢰하며 실제 생성 시점과 schema hash는 #10의 남은 계약이다.

## 2. 범위 및 descriptor 기반 전이 정책

[evidence v0.2](evidence-contract-v0.2.md)의 exact/explicit bridge 규칙을 유지한다. 그 bridge를 새 도구마다 사람이 숨은 정답을 보고 연결하는 것은 zero-shot 실험을 무효화한다. 대안 후보로 사전에 고정한 공개 descriptor 규칙으로 bridge를 생성한다.

- exact: 같은 정규화된 tool identity, version, environment와 공개 descriptor/조건 일치.
- descriptor_transfer: 다른 tool identity라도 같은 환경, 다섯 descriptor 및 네 pre-context/action feature가 모두 known이며 동일하고, 미리 고정한 allowed operation에 속할 때만 적격으로 삼는다. 같은 도구의 이전 version은 이 규칙으로 우회하지 않는다.
- 규칙은 관측·정답에 의존하지 않고 사전에 version/hash 및 available sequence/time을 고정한다. query가 읽은 snapshot보다 뒤에 commit된 policy 또는 prior를 사용하지 않는다. 참조의 같은 log seq 가정과 시간 검사는 #10의 후보 계약이며 registry의 진위·append 원자성을 구현한 것은 아니다.
- unknown/missing은 wildcard가 아니다. V0의 보수적 예측기는 필수 공개 조건이 누락되면 prior-only 분포와 forced abstention을 반환한다. 미관측 변수를 기존의 정상값으로 채우거나 오류 코드로 추정하지 않는다.
- 모든 비교군에서 동일한 공통 적격 후보 집합 A(q,c)와 source cutoff를 제공한다. 모델별 learned addressing/assignment는 이 후보 안에서 비교한다. 엄격한 descriptor equality는 이번 참조 baseline의 제한이고, 학습된 관계 전이를 막는 영구 규칙이 아니다. 사전에 승인한 더 넓은 범위에서는 별도 실험군으로 관계·조합 전이를 검증하되 정보 예산은 같아야 한다.

실제 참조 코드는 활성 observation snapshot을 입력받는 독립 witness이며 v0.2 event replay와 production API를 연결하지 않았다. scope/policy/time invariants의 통합 검증은 #10/#11에 남는다.

## 3. 결과와 평가의 분리

초기 synthetic outcome space Y는 다음 다섯 **관측된 상태**로 제한한다.

| 관측 코드 | y |
| --- | --- |
| OK | success |
| INPUT_REJECTED | input_rejected |
| AUTH_REJECTED | auth_rejected |
| TRANSPORT_ERROR | transport_error |
| OTHER_ERROR | other_error |

success는 관측된 성공 코드이지 사용자의 최종 목적을 달성했다는 보장이 아니다. AUTH_REJECTED라는 메시지를 실제 원인이 인증 키 만료라고 해석하지 않는다. 관측 결과가 확보되지 않았다면 null/missing으로 유지한다. 이는 transport_error나 other_error와 동의어가 아니다. 알 수 없는 코드를 임의로 success/실패에 매핑하지 않는다.

Declaration, Assessment, Hypothesis는 별도 객체다. LLM의 가설·평가자 판정을 새로운 환경 관측으로 Write하지 않는다. raw observation, 판정/품질, 잠재 원인, 목표별 utility/reward를 각각 보존한다. 향후 지연·비용·결과 품질을 평가하려면 실행 후에만 관측되는 다차원 outcome vector를 별도 정의한다. 현재의 5-class 모델이 전체 품질/비용을 예측한다고 주장하지 않는다.

## 4. 분포 예측 및 잘못된 prior

비신경망의 강한 최소 대조군으로, 고정된 양의 categorical prior p0, prior strength λ>0과 적격한 경험의 group-normalized outcome count를 이용한다.

그룹 g의 모든 적격 관측 G_g를 분모로 쓰고, 결과가 알려진 관측만 class count에 기여한다.

$$
c_y=\sum_{g:|G_g|>0}\frac{1}{|G_g|}\sum_{i\in G_g}\mathbf 1[y_i=y],\quad
m=\sum_y c_y,\quad
m_{\rm missing}=|\{g:G_g\ne\emptyset\}|-m.
$$

$$
\widehat p(y\mid q,A)=\frac{\lambda p_0(y\mid q)+c_y}{\lambda+m}.
$$

이것은 group-weighted smoothing 후보이지 실제 그룹 독립성을 증명하거나 Bayesian posterior calibration을 보장하는 것이 아니다. p0은 현재 참조에서 상수 벡터. LLM에서 얻은 q별 prior, source 신뢰도/예측 불확실성 모델은 후속 대조군이다. prior의 정보나 강도를 결과를 보고 조정하지 않는다. 명세 기반 prior-only, uniform prior, 의도적으로 잘못된 prior, evidence-only에 가까운 설정(양의 smoothing 유지)을 validation에서 비교한다.

한 그룹에 known 1개·missing 1개가 있다면 known mass=0.5, missing mass=0.5이다. missing을 먼저 버려 분모를 줄이면 known 증거를 과대 평가한다. 알려진 결과만 조건부로 추정하는 현재 식은 missing-not-at-random 문제를 해결하지 않는다. missing fraction을 별도 보고하고 과도한 경우 기권한다.

관측의 철회/정정 후에는 같은 적격 집합과 prior/model 버전에서 그룹 기여를 다시 구성한다. [group delta](relation-revision-v0.2.md)의 차분 원리를 사용할 수 있으나 이 witness는 매번 전체 eligible snapshot을 직접 합산한다. 별도 증분 predictor/cache·semantic recovery 실험은 아직 없음.

## 5. 정보 부족과 경쟁 가설

두 가능한 세계 W1,W2가 동일한 공개 query 및 관측 history를 제공하지만 숨은 실제 원인만 다르다면, 해당 정보만으로 원인을 선택할 수 없다. 단순 반례로 동일 관측에서 결과가 y1 또는 y2인 두 세계가 각 1/2 확률이라면, 어느 결정론적 classifier도 평균 정확도 1/2을 넘을 수 없다. 확률 예측은

$$
-\tfrac12\log p(y_1)-\tfrac12\log p(y_2)\ge \log 2
$$

이며 equality는 두 결과에 각각 1/2을 할당할 때 성립한다. 현재 reference는 모든 클래스에 양의 prior를 두므로 equality는 일반적으로 달성하지 못한다. 이는 합성 두 세계의 반례이지 실제 도구 환경의 성능 상한이 아니다.

기권은 **관측 가능한** 정보와 정책으로 결정해야 하며, evaluator가 숨은 원인을 알고 있다는 이유로 특정 query를 직접 abstain 처리하면 안 된다. 원인 질문에는 V0가 항상 not_inferred를 반환한다. P15 경쟁 원인과 구조 변경은 장기 범위다. 후속 명시 가설 후보는 assumption set, 지지/상충 관측, 유효 scope, 후보 likelihood/식별 가정을 갖추어야 하며, 실제 원인을 비교할 데이터나 개입이 없으면 unidentifiable을 유지한다.

## 6. 목표와 행동 정책의 분리

q와 A에서 결과 분포 p를 먼저 계산하고 목표 g의 utility U_g로 후속 결정을 정의한다.

$$
V_g(a\mid x,A)=\sum_y p(y\mid x,a,A)U_g(y,a).
$$

이는 단일 실행 결과의 기대 효용이며 다단계 RL/GPI에 대한 주장이 아니다. 동일 q·기억·model에서 utility만 변경해도 p는 그대로여야 한다. 목표가 입력/환경/사용 가능한 행동을 바꾸면 q도 달라질 수 있으므로 무조건 같은 p를 강제하지 않는다.

예를 들어 A의 분포가 (.80,.02,.15,.02,.01), B가 (.65,.30,.01,.03,.01)일 때 성공만 1인 목표는 A(0.80)를 선택한다. 인증 거절을 -5로 추가 평가하면 A(0.05), B(0.60)로 선호가 뒤집힌다. 두 분포는 변경되지 않는다. 이는 계산 예시이지 실제 도구 실험 결과가 아니다.

후속 matched multi-goal 평가: 동일 고정 로그·후보 행동·환경 outcome을 두고 utility table을 교체한다. goal-conditioned policy를 비교할 때에도 동일 초기 정보 및 호출 예산을 사용하고 선택 경로가 다른 실제 경험을 만들면 별도 기록한다. 목표에 따른 관측 자체의 의미 변조를 금지한다. abstained 분포를 행동 실행으로 자동 변환하지 않는다. 실제 실행 선택에는 별도 허용/기권 정책이 필요하다.

## 7. 불확실성 및 기권 정책

확률 크기나 group mass를 보정된 confidence/independent sample size로 간주하지 않는다. 결과 예측기는 p, known/missing mass, group count, eligibility references, policy/prior/snapshot version 및 forced-abstain reason을 제공한다.

초기 선택 규칙: 필수 feature가 누락되었거나, known mass가 m_min보다 작거나, missing fraction이 설정 상한을 넘거나, max_y p(y)가 τ 미만이면 기권한다. 그 외에는 argmax (고정 class order로 tie-break). 이는 heuristic selective classifier; risk 보장은 아니다.

τ, m_min, missing 상한 및 최소 accept 수는 pilot/validation으로 설정하고 test 전에 고정한다. 참조 threshold search는 validation의 독립 그룹별 하나의 labeled query와 고정 grid, 고정 m_min/missing gate만 지원한다. 목표 empirical risk와 최소 accepted count를 충족한 후보 중 coverage 최대, 동률 시 risk 최소, 다시 동률이면 τ 최대를 선택한다. 적합 후보가 없으면 reject-all (threshold=null). validation의 empirical error는 모집단 위험 상한이나 신뢰구간이 아니다.

- predictive NLL, multiclass Brier, top-label accuracy 및 fixed-bin top-label ECE: 모든 labeled query (기권 포함)에 대해 계산.
- coverage: 전체 query 중 accepted 비율. labeled coverage도 분리.
- selective risk: accepted labeled query 중 오분류 비율; accepted labeled=0이면 undefined(null), 0으로 쓰지 않는다.
- unknown/missing 평가 label 및 accepted-unlabeled count는 별도 보고. missing-not-at-random이면 관측된 위험이 전체 위험의 대표값이라고 주장하지 않는다.
- held-out risk-coverage 곡선과 group-level confidence interval은 #13에서 사전 등록. test 결과를 보고 threshold를 조정하지 않는다. 고정된 threshold 외 curve는 평가용이고 모델 선택용이 아니다.

## 8. 검증 가능한 전이 모드

| 모드 | train/validation/test 분할 및 관측 허용 | 판정 |
| --- | --- | --- |
| exact/in-scope | 같은 도구·버전; episode·attempt-group·시간 독립 query | 기본 결과 예측 |
| rename stress | identity를 재지정하되 기능/조건 유지. 별도 paired 변환, 같은 원본을 독립 train/test로 간주하지 않음 | 이름 암기 및 기능 feature 불변성 |
| composition holdout | 공개 feature 구성 요소는 train에서 나타나지만 특정 조합은 train/validation에 없음. 조합·episode·group leakage 검사 | 단순 교차 빈도와 관계 표현의 합성 일반화 |
| family/template holdout | 생성 계열·템플릿·canonical tool identity·episode·group을 train/validation/test에서 분리. 동일 템플릿의 rename을 새 family라 부르지 않음 | 실제 unseen implementation family에 대한 전이 후보 |
| condition/version shift | version 또는 관측 가능한 조건 조합을 holdout; 알려진 변경과 숨은 변경 분리 | 유효 scope와 uncertainty 검증 |
| zero-shot | 대상 tool identity의 모든 version에서 나온 실행 경험이 training support에도 없고, query 이전 target-support 0 | 공개 descriptor와 source experience만 이용 |
| support-adapted | 동일 family holdout 위에 test 대상의 과거 support를 별도로 허용. 실행 전에 제공한 target support group 수와 raw call budget을 모두 제한 | 기존 경험과 새 관측에 의한 적응. query와 동일 episode 금지 |

가령 family holdout에서 test support-adapted 로그는 파라미터 학습/validation에 넣지 않고 고정된 배포 memory update만 한다. 같은 target support도 해당 query 이전 commit이어야 한다. 여러 test query를 순차적으로 수행할 때 이미 본 outcome을 memory에 넣는 online prequential 모드와 query마다 support를 재구성하는 isolated 모드를 분리한다.

참조는 family/template/tool/episode/group의 전역 정규화된 split metadata에 대한 교차 partition guard와 target tool/group/call 수의 제한된 fixture guard만 제공한다. 아직 composition/condition generator, full provenance 및 실제 로그의 raw call accounting은 없다. query의 숨은 평가 label이 feature 안에 들어가지 않는다는 전체 데이터 감사도 #13의 조건이다.

## 9. 요구사항 추적과 후속 관문

| 원칙 | 이번 명세의 검증 계약 | 현재 범위 |
| --- | --- | --- |
| P08/P09 | descriptor·ID 분리, scope 및 version gate, family/template split, zero-shot/adapted | 합성 guard/예제만 통과; 의미 일반화 미검증 |
| P13/P14 | 오류 가능한 p0; prior-only 및 반례 관측 비교 | fixed categorical prior만 검증. 실제 LLM prior는 M6 |
| P15/P16 | 원인 not_inferred, 가설/관측 분리, indistinguishable-world 반례 | 경쟁 가설 inference/구조 발견 후속 |
| P17/P18 | group denominator, missing mass, 전후 snapshot 및 수정 | full recomputation witness; 증분 연동 및 실제 가설 재평가 후속 |
| P19 | 강제 기권, mass/confidence gate, risk/coverage/NLL 및 validation threshold | 수치 fixture 검증; 경험적 calibration/CI 미측정 |
| P20/P21/P22 | 동일 outcome 분포, 목표별 utility 분리 및 다목표 평가 | 분리 fixture 통과; 다행동 순위 변경 및 실제 목표 holdout 후속 |
| P23 | 동일 고정 로그/비용, 예측 vs 행동 정책, learning vs representation 효과 분리 | M4 사전 실험 설계 및 M7 정책 비교 미착수 |

[참조 실행 기록](../research/results/outcome-transfer-v0.1.json)과 [참조 코드](../research/reference/outcome-transfer-v0.1.mjs)를 함께 확인한다. 최초 개발 실행의 mixed-missing fixture는 reserved ID를 사용해 실패했으며, fixture를 정정하고 policy/지원 예산 검사를 추가한 최종 실행의 47개 테스트가 통과했다. standalone Node entrypoint/CI 및 기존 event-replay와의 통합 실행은 독립 검증 전이다.

이 단계는 #12의 설계 후보와 단위 계약을 구체화했다. 전체 평가 프로토콜/데이터 생성, 다행동·다목표 ranking test, #10/#11의 source/policy/replay 연동 및 #13의 사전 등록이 남는다. P01~P23 전체나 학습·전이·신규성의 달성을 주장하지 않는다.
