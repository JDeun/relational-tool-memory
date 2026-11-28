# RTM v0.2 실제 E/R 기여량과 정확한 기억 재생 — G03 통합 계약

2026-11-28. [수학 명세](mathematical-design-v0.2.md) §4, 8–9, [정보 가용성](mathematical-admission-v0.2.md), [정확 dyadic 집계 T17/T18](mathematical-numerical-v0.2.md), [대조군](mathematical-comparators-v0.2.md)의 후속. 이번 작업은 **실제 standalone E/R forward의 추론용 집계 oracle**을 authoritative historical view에 연결한다. 기존 개념 기준선, 학습 목적 및 reverse AD를 유지한다. M4 학습·효용 실험은 금지한다.

## 1. 기존 집계 검증의 범위와 해결할 문제

독립 numerical witness의 weight 계산 순서는 fl(a/k)였으나 기존 신경망 E는 fl(a·fl(1/k)), R은 fl(exp(−γd)·fl(fl(1/k)/P)) 순서로 계산한다. 같은 실수 수식이라도 binary64 반올림 결과는 다를 수 있다. 따라서 독립적으로 생성한 coefficient를 합산해 정확한 재생을 보였다는 사실만으로 실제 forward의 상태를 검증했다고 주장할 수 없다.

이번 계약은 실제 neural graph에서 계산한 rounded weighted value와 mass를 **그대로** 추출한다. coefficient를 두 번째 방법으로 재계산하거나 다시 group weight를 곱하지 않는다. mask와 group denominator는 기존 forward에서 결정된다. E=1 및 R=36의 각 slot이 33개 coordinate를 갖는다.

$$
\widehat w_{ri}=\text{actual binary64 weighted mass},\qquad
\widehat v_{rij}=\operatorname{fl}(\widehat w_{ri}u_{ij}),
$$

$$
t_{ri}=(\widehat v_{ri1},\ldots,\widehat v_{ri32},\widehat w_{ri}).
$$

E의 epsilon은 summand에 포함하지 않고 exact sum을 반올림한 후 한 번 더한다. R slot의 epsilon과 log/readout, 두 번째 slot-to-query pooling, gate, affine projection, softmax는 기존 deterministic float64 연산으로 수행한다. 전체 신경망을 정수 연산으로 바꾼 것이 아니다.

## 2. T19 — 실제 기여량의 그룹 차분과 deterministic readout

고정된 encoder/parameter/query/registry에 대해 현 historical view의 실제 rounded terms를 $t_{ri}$라 한다. 각 coordinate의 dyadic integer 변환 $J$는 [T17](mathematical-numerical-v0.2.md)의 정의를 사용한다.

$$
Z_{rg}=\sum_{i\in G_g}J(t_{ri}),\qquad
Z_r=\sum_g Z_{rg}.
$$

새 view에서 변한 그룹의 이전/현재 contribution을 정수 차분한다.

$$
Z'_r=Z_r+\sum_{g\in D_r}(Z'_{rg}-Z_{rg}).
$$

기여 fingerprint는 group 내 observation revision ID와 실제 rounded term vector의 canonical tuple이다. 변경된 group의 모든 term을 새로 산출하고 비교한다. 신규/삭제/이동/정정뿐 아니라 group 분모가 변한 경우도 반영한다. 모든 masked-off slot contribution은 정확한 0으로 처리한다. E의 eligibility는 기존 graph의 query readiness를 따른다.

**논증.** 정수 덧셈의 선형성 및 T17에 의해 변경 그룹을 정확히 식별하면 $Z'_r$는 새 rounded terms의 row-wise full sum과 동일하다. 모든 slot의 exact integer vector가 동일하면 round-to-nearest-even으로 만든 숫자 상태도 동일하다(canonical +0). 동일한 q, parameter, prior, slot ordering과 결정적 downstream readout을 사용하면 $m_E,m_R,n_r,p$ 역시 fresh exact replay와 동일하다. 이는 고정 runtime/산술 경로에서의 계산적 동일성이다. 다른 하드웨어나 transcendental implementation의 bitwise identity를 보장하지 않는다.

실제 graph가 생성한 term을 그대로 사용했기 때문에 이전 T18의 division-first witness와 termwise equality를 가정하지 않는다. 각각의 exact integer sum은 해당 **정의된 rounded summands**에 대한 정확성만 보장한다. 현 E/R ordering은 group reciprocal(및 R의 P division), weighted mass multiplication, value multiplication 및 final rounding으로 구성된다. coefficient와 value를 이미 고정된 binary64 입력으로 해석하고 intermediate가 normal이며 overflow/underflow가 없다는 가정에서 각 좌표의 합산 오차는 보수적으로 $\gamma_5\sum_i |a_{ri}u_{ij}/k_g|$ 형태로 제한된다(R의 P normalization을 포함한 ungrouped coefficient 정의를 사용한다). 이 조건부 기본 연산 분석은 activation/encoder 자체의 오차를 포함하지 않는다. subnormal term에는 T18과 같은 별도 absolute error 항이 필요하며 whole-model tight bound는 여기서 주장하지 않는다.

## 3. 정확한 dependency 및 과거 시점

[math-admission](mathematical-admission-v0.2.md)의 MathLedger가 결정 시점 capture의 prefix에서 view를 구성한다. 사용자가 임의의 active rows나 dependency version을 전달하지 않는다. witness는 다음 내용을 canonical serialization으로 묶는다.

- actual parameter contents (caller의 임의 model version 명칭이 아님), graph/arithmetic/group-rule ID
- query feature, p0, vocab/prior/policy registry revision
- immutable descriptor 및 manifest revision

위 내용이 달라지면 전체 aggregate cache를 재구축한다. time/cutoff/support 자체가 바뀐 경우는 동일 graph dependency에서 새 authoritative view의 모든 실제 weighted term을 재계산해 그룹 fingerprint를 대조한다. cutoff를 그대로 cache version에 넣어 모든 query에서 무조건 rebuild하는 방식을 피하되, 과거의 예측 결과는 원래 immutable capture에서 언제든 재현한다. parameter change는 이전에 학습된 parameter의 데이터 영향까지 제거하는 unlearning이 아니다.

cache 객체는 하나의 Ledger instance에 bound되어 있다. slot별 변경 group과 direct oracle을 모두 검사한 다음 한 번에 새 상태를 publish한다. invalid input/실패한 검증으로 이전 state가 일부만 바뀌지 않도록 한다. 외부에 반환하는 배열은 내부 exact state 자체가 아니다. canonical content identity는 암호학적 서명이나 외부 source 진위 보장이 아니며, persistent/multi-writer cache, parameter snapshot의 서명 및 production transaction은 미구현이다.

## 4. 코드 경계와 비교 방법

[math-neural-replay-v0.2.mjs](../research/reference/math-neural-replay-v0.2.mjs)의 ExactNeuralReplay는 실제 [vectorForward](../research/reference/math-backward-v0.2.mjs)의 optional audit callback에 연결한다. callback 없는 기존 순전파와 역전파의 연산 순서는 보존한다. audit를 사용할 때는 needGrad=false 및 q.y=null을 강제한다. rounded integer accumulator에 미분을 정의하지 않고 기존 training AD를 바꾸지 않는다. [math-replay-legacy-v0.2.mjs](../research/reference/math-replay-legacy-v0.2.mjs)는 이전 커밋의 forward 함수 본체를 고정해 같은 primitive 위에서 일반 inference regression을 비교한다. 전체 독립 neural implementation이 아니다.

각 slot에 대해 incremental group integer state를 별도의 direct row-wise integer sum으로 확인한다. 같은 query에 대해 fresh empty cache로 다시 실행한 exact full replay 및 최종 확률도 비교한다. ordinary historical forward와 exact-aggregate readout은 서로 다른 합산 방법이므로 허용오차로 대조하고 그 차이를 별도로 기록한다. exact state에 관한 비교는 정수 및 canonical numeric equality, ordinary forward 비교는 수치 오차다.

현재 reference는 모든 eligible row의 coefficient/value를 매번 생성하고, 기존 ordinary accumulation을 수행한 뒤 exact 상태로 교체한다. full oracle까지 매번 수행한다. **기여량 계산이나 full view scan을 절약하는 실제 고성능 cache가 아니다.** 그룹별 exact state의 correctness witness이며, 시간/메모리 비용 및 BigInt 최적화는 따로 검증해야 한다. 이번 scope는 기존 standalone E/R의 9개 field, 각 vocabulary size 4, 32 memory dimension 및 36 pair slots이다. 일반 comparator/가변 vocabulary 및 LLM 경로에 동일 audit를 연결한 것은 아니다.

## 5. 실제 검증 결과

| 검사 | 결과 |
| --- | ---: |
| 새로운 검증 그룹 | 7/7 |
| cached vs fresh actual neural inference | 43 |
| 전체 1221차원 exact 좌표 대조 | 52,503 |
| 시드 고정 정정 및 그룹 이동 | 24 |
| cached vs fresh exact state/최종 확률 | 일치 (검증된 모든 사례) |
| ordinary vs exact inference 확률 최대 절대 차이 | 5.551115123125783e-17 |
| ordinary vs exact readout/mass 최대 절대 차이 | 1.1102230246251565e-16 |
| 한 상태 정정 fixture의 예측 확률 최대 변화 | 0.0000258297483894665 |
| 이전 ordinary forward 회귀 오차 | 0 |

유효기간 만료, delayed addition, 정정, 그룹 이동, 철회, 과거 query replay, same-time commit의 순서, query/prior/parameter dependency change, missing query, 실패 시 cache 보존을 확인했다. 정정 fixture의 확률 변화는 새 근거가 실제 신경망 예측까지 전달된다는 증거이다. 변화 방향이 정답에 가까워졌다는 증거는 아니다.

[결과 JSON](../research/results/math-neural-replay-v0.2.json)은 실제 V8 실행 기록이다. 독립 Node CI는 후속 기록에 추가한다. 이 검증은 G03의 실제 E/R 경로와 T17 exact aggregate를 연결한 제한적 증거이다. G01 source/partition/parameter freeze, G03 전체 forward/backward finite precision 및 production cache 비용, G06 risk gate와 검증 artifact, G08 근접 선행성 및 G09 최종 수학 감사가 여전히 남아 있다. 모델 학습·held-out 성능 평가·M4 진입을 하지 않는다.


## 6. 첫 standalone CI 실패와 보완

[첫 CI](https://github.com/JDeun/relational-tool-memory/actions/runs/46120670784)에서 기존 11 step은 성공했으나 신규 suite는 1/7 통과했다. 원래 V8 함수 실행에는 존재한 validateAggregate가 파일 serialization에서 누락되어 6개 test가 ReferenceError로 실패했다. [실패 기록](../research/results/math-neural-replay-v0.2-ci-initial-failure.json). 집계 mass-bound 검사를 제거하거나 허용오차를 완화하지 않고 helper를 복구했다. 또한 reusedGroupBlocks라는 반환 이름을 실제 distinct group 수를 나타내는 reusedGroups로 바꾸었다. 저장소 모듈 본체로 재실행한 [V8 후속 기록](../research/results/math-neural-replay-v0.2-rerun.json)에서 7/7 및 동일 43 inference/52,503 coordinate가 통과했다. 최초 결과 JSON은 수정하지 않았다. 새 standalone CI 성공 여부는 다음 기록에서 별도 확인한다.


## 독립 Node CI 후속 확인

[GitHub Actions run 46120756466](https://github.com/JDeun/relational-tool-memory/actions/runs/46120756466), 검증 대상 commit `910cbca65b3dfcca0144d631ce9c877cad11efc0`, job `140904509733`: completed/success. 기존 11개 및 신규 Actual neural contribution and exact replay를 포함한 12개 검증 step 모두 성공. [CI 기록](../research/results/math-neural-replay-v0.2-ci.json). 최초 standalone 실패와 V8 재검증 기록은 별도 보존했다. 이 확인은 동일 구현의 독립 Node 22 실행 성공이며 M3 전체 완료, model fitting, semantic recovery 또는 cache acceleration의 증거가 아니다.
