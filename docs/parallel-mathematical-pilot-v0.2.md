# RTM 병렬 수학 탐색 002 — 기억 의존 목적과 관계 후보의 생성·퇴역

2026-11-28. [병렬 계획](parallel-research-tracks-v0.1.md), [탐색 001](parallel-mathematical-pilot-v0.1.md), [Track A #14](https://github.com/JDeun/relational-tool-memory/issues/14), [Track B #15](https://github.com/JDeun/relational-tool-memory/issues/15). 기준 commit 4cffeff2195523c6440a9df0510924008c8afe94. **M3 수학 검증 및 반증 fixture**이다. 두 트랙의 실제 fitting, held-out 성능 비교, 인과 변수 발견을 수행하지 않았다. 아래 새로운 목적과 구조 정책은 후보이며 원래 개념 v0.3이나 A의 기존 목적 함수를 덮어쓰지 않는다.

## 1. A-004 / T21 — 같은 query, 다른 history에서의 기억 의존성

### 문제와 조건

기존 NLL은 query feature만으로 결과가 예측 가능한 데이터에서 memory path가 무력화돼도 낮아질 수 있다. 목적 함수가 기억 의존성을 구분하는지 검사하기 위해 **동일한 pre-outcome x, prior, support size/group과 공개 조건을 가지면서 support의 과거 관측 결과 및 평가 대상 결과가 다른** 두 개의 수학 fixture를 구성한다. q+의 별도 target은 success(0), q-는 other_error(4)이다. 각 support는 같은 known feature를 가진 한 개의 과거 관측이며 그 결과가 각각 success 및 other_error이다. 실제 운영 로그의 결과를 바꾸거나 관측하지 않은 반사실적 정답을 부여하는 실험이 아니다. 두 target은 수작업으로 명시한 constructed worlds의 label이다.

실제 기존 19,002 parameter ER vectorForward를 사용한다. training objective의 일부로 도입할 수 있는 paired diagnostic 후보를 다음과 같이 정의한다.

$$
D_\phi=
\log\frac{p_\phi(0\mid q_+,A_+)}{p_\phi(4\mid q_+,A_+)}
-\log\frac{p_\phi(0\mid q_-,A_-)}{p_\phi(4\mid q_-,A_-)},
$$

$$
L_{\rm pair}=
-\tfrac12[\log p_\phi(0\mid q_+,A_+)+\log p_\phi(4\mid q_-,A_-)]
+\lambda\,[\max(0,m-D_\phi)]^2.
$$

이번 fixture는 margin m=2, weight λ=0.1이다. 기존 probability floor 덕분에 log가 유한하다. squared hinge는 경계에서도 1차 미분 가능하다. 값은 실제 데이터/validation으로 최적화한 것이 아니다. 두 query의 context나 prior 자체에 결과를 구분하는 정보가 있으면 아래 bypass 논증은 성립하지 않는다. 단순 support shuffle에 원하는 반사실 target을 임의로 붙이는 것은 금지한다. 후속 fitting에서 실제 matched pair의 구성 및 label provenance를 별도 설계해야 한다.

**T21.** memory를 무시하는 어떤 predictor도 동일한 x/prior에 동일한 p를 반환하면 D=0이다. 양의 m과 λ에 대해 margin penalty는 λm²>0이다. 또한 p0+p4≤1이므로 AM-GM으로 p0 p4≤1/4, pair NLL≥log 2. 이는 조건부 loss 하한이지 모든 실제 데이터에서 memory-using solution이 더 좋다는 보장이 아니다. probability floor가 나머지 class에 양의 mass를 남기면 이 하한은 느슨해진다.

### 실제 수식 검증

고정 파라미터를 직접 구성했다(학습 결과가 아님). gate=.5, uniform prior. E-only witness는 W_o의 E outcome channels 0/4를 +2/-2로 연결하고 R branch 출력은 0으로 둔다. R-only witness는 W_R의 해당 normalized outcome channels를 +5/-5로 연결하고 W_o의 R channel을 5로 연결한다. 공통 output head는 hidden 첫 coordinate를 success/other_error logits의 +5/-5 weight로 사용한다. 모든 파라미터는 기존 [-5,5] 범위 안에 있다. 이 두 witness는 동일 ER graph의 parameter specialization이며 각각의 별도 폭/parameter matched 모델 학습이 아니다.

| 구성 | paired NLL | margin D | 추가 penalty |
| --- | ---: | ---: | ---: |
| memory bypass (W_o=0) | 1.6094379124 | 0 | 0.4 |
| E-only constructed solution | 0.0617291107 | 12.0134834483 | 0 |
| R-only constructed solution | 0.0371628676 | 12.2638699186 | 0 |

기존 vectorForward의 class-specific NLL gradient로부터 ∇log(p0/p4)=∇NLL4−∇NLL0을 사용한다. 네 번의 class-specific forward/reverse 결과를 조합하여 paired derivative를 계산했다. 12 parameter blocks에서 최대 절대 derivative 좌표 하나씩을 골라 central finite difference(h=1e-5)와 비교했다. 최대 차이 3.5075137076474167e-11. 이 검사는 전체 좌표의 독립 AD가 아니며, 새 loss의 학습 실행이 아니다.

### A-005 / A-006: 목적 개선의 반례도 유지

- E-only witness가 margin penalty를 0으로 만든다. 따라서 paired objective는 memory sensitivity를 요구할 수 있어도 R 또는 E/R 상보적 학습을 강제하지 못한다.
- W_o와 W_y를 함께 0으로 두면 margin penalty가 0.4로 남아 있는데도 W_o의 data gradient는 0이다. output head bias에는 nonzero gradient가 남는다(최대 .297). 전체 stationary point, 모든 초기값의 실패 또는 전역 최적점이라는 주장이 아니다. 단순 loss 추가로 초기화/최적화의 퇴화가 자동 해결되지 않는다는 반례다.
- R-only constructed solution에서 같은 x로 support outcome만 바꾸면 예측이 반전된다. W_o=0인 대조는 바뀌지 않는다. 이는 고정 mathematical fixture의 history sensitivity 검증이다.

**결론:** margin/NLL 후보는 진짜 history-dependent pair의 bypass를 낮은 loss로 숨기기 어렵게 만든다. 하지만 의미 있는 관계 표현을 보장하지 않는다. 별도 relation-specific falsification, E/G/R ablation 및 matched budget, label provenance, 원래 NLL 대비 비교, G06의 gate/uncertainty 통합이 필요하다. loss를 본 모델에 기본 채택하지 않는다.

## 2. B-003 / T22 — 유한 grammar의 지속적인 관계 구조 변경

탐색 001의 B1은 고정 통계 index와 동등했고 B2는 두 predictive rule의 점수 재평가에 한정되었다. 이번에는 **관측된 공개 변수 사이의 결합 후보를 추가·퇴역·재활성화**하는 제한적 상태 전이를 별도로 제안한다. 그래프/GNN, latent memory, 자유로운 변수 발견은 선택하지 않았다.

### 2.1 정보 및 후보

MathLedger의 단일 source scope(tool=src, version=1, environment=lab), 같은 vocabulary/manifest, active train observations만 사용한다. 현재 commit clock과 validity interval, immutable capture chronology로 evidence를 고른다. auth∈{valid,invalid}, network∈{online,offline}을 두 binary predicate a,n으로 사용한다. unknown/OOV 또는 missing outcome은 scoring에서 제외하지만 group 분모를 그대로 유지한다. 다른 scope나 held-out outcome은 scoring에 넣지 않는다.

초기 활성 후보는 auth invalid ⇒ failure(H_a), network offline ⇒ failure(H_n)이다. 사전에 **유한 후보 grammar**에 결합 H_and=a∧n, H_or=a∨n을 등록하고 두 결합의 활성 여부만 동적으로 변경한다. 각 rule이 예상하는 observed status class에 .8, 나머지 4 classes에 .05씩 할당한다. failure status는 OTHER_ERROR, success는 OK로 고정한다. 실제 root cause를 예측하는 것이 아니다.

$$
s_h(c)=
-\alpha(k_h-1)+
\sum_{g}\frac1{|G_g|}
\sum_{i\in G_g:\,known}\log p_h(y_i\mid a_i,n_i),
$$

k_h는 predicate 수(1 또는 2), complexity penalty α=log 2. 활성 후보의 상대적 weight는 softmax(s_h). 그룹 평균 log score와 복잡도 penalty를 사용한 경험적 ranking이지 Bayesian posterior 또는 causal confidence가 아니다. grammar와 likelihood를 fixture 이전에 정의하며 실제 query label로 구조를 선택하지 않는다.

### 2.2 전이 정책 및 replay

각 명시적 structure decision cutoff c에서 ordered historical prefix를 replay한다. 초기 단일 rule은 경쟁 가설로 항상 유지한다.

1. 모든 grammar 후보의 score 및 contributor revisions, contradiction을 재계산한다. 현재 active compound가 best single보다 EXIT=.5 log 2 이상(아래 slack 포함, strict)을 잃으면 RETIRE한다.
2. 남은 active 중 best incumbent와 비교한다. 비활성 compound가 ENTER=log 2를 초과하는 score gain을 갖고, candidate가 맞고 incumbent가 틀린 known observation을 가진 group이 하나 이상일 때 가장 높은 score 하나를 추가한다. 이미 도입된 id이면 REACTIVATE, 처음이면 ADD. tie-break는 고정 lexical id이다.
3. state에 active/ever set, cutoff/clock, score/weight, 근거 revision/contradiction 및 structure event를 기록한다. 원본 경험을 변경하지 않는다. 이후 새 구조 선택은 이전 관측의 새로운 label을 합성하지 않는다.

유한정밀도에서는 score difference가 threshold보다 1e-12·max(1,|s1|,|s2|) 더 큰 경우에만 통과한다. 이는 근접 threshold tie에 대한 명시적인 방어적 휴리스틱이며 rigorous directed-rounding certificate가 아니다. ENTER/EXIT 및 group-count gate는 탐색 후보로 선택했으며 실제 validation 최적화 값이 아니다. 특히 하나의 group이 별도 ID를 가졌다고 독립성이 보장되지 않는다.

**T22.** cutoff 순서 및 grammar, scoring, decision rule이 고정된 deterministic transition U라면, recorded ordered schedule을 재실행한 state는 동일 prefix에서 순차 갱신한 state와 같다. 초기 state 동일, 각 단계의 source view/이전 state 동일에 대한 귀납법으로 성립한다. cutoff마다 현재 active candidate와 ever history를 사용하므로 마지막 active evidence만의 permutation-invariant function이라고 주장하지 않는다. proposal schedule 자체도 버전이 있는 input이다. structure decision은 과거 evidence cutoff를 참조하며 현재 witness는 in-memory schedule만 보유한다. 실제 registry event로 commit 및 암호학적 artifact freeze를 한 것은 아니다.

### 2.3 실행 결과

| prefix | 새 관측/정정 | 활성 구조 | and 상대 점수 |
| ---: | --- | --- | ---: |
| 19 | 00 OK, 11 failure (동일 설명 가능) | auth, network | 미활성 |
| 20 | 01 OK 추가 | auth, network | 미활성 |
| 21 | 10 OK 추가 | and, auth, network | 0.8 |
| 22 | 01 기록을 failure로 정정 | auth, network (and 퇴역) | 미활성 |
| 23 | 01 기록 정정 복구(OK) | and, auth, network (재활성화) | 0.8 |
| 24 | 10 기록 철회 | auth, network (and 퇴역) | 미활성 |

표의 bit pair는 (a,n)이다. 새로운 AND는 사전에 알려진 grammar에 있던 결합 후보이며 새 변수/원인 발견이 아니다. 00/11의 과거 근거가 신규 AND scoring에 포함되는지, superseded revision/철회가 활성 scoring에서 제외되는지, archive에는 남는지 검사했다. 6 structure states를 ordered replay로 독립 재구성하여 canonical equality를 확인했다. 실제 inference query나 held-out label에 의해 후보가 선택되지 않는 경계도 검사했다.

## 3. B-004 — 시간 경계의 실제 계약 오류 발견

기존 탐색 001의 hypothesis helper는 archive의 최대 availableAt을 현재 시간으로 사용했다. 마지막 event가 retraction처럼 새 observation revision을 생성하지 않으면 그 시간은 실제 마지막 commit보다 이전일 수 있다. 따라서 유효기간 만료를 놓칠 수 있다. 이전 fixture는 이 경계를 포함하지 않았다.

MathLedger.snapshot(c)에 replay가 반환한 실제 committedAt 필드를 추가했다. 기존 호출자의 active/archive/seq와 모든 기록을 보존한다. 새 B scoring은 committedAt을 사용한다. retraction-only commit의 clock=7, archive max=4인 fixture에서 validTo=6인 관측을 확실히 제외했다. 탐색 001의 역사적 코드는 유지하며 그 helper를 일반 validity oracle로 재사용하지 않는다.

## 4. B-005 — 그룹 의존성 및 구조 탐색 한계

같은 group 안의 동일한 결과를 반복하면 그 group의 평균 score는 그대로다. 동일 evidence를 임의로 다른 group으로 분할하면 score가 달라질 수 있다. 이는 기존 group normalization이 독립성/정보량을 자동 추정하지 못함을 다시 확인한 반례이다. 결과 관측이 없거나 두 단일 후보가 관측상 동치이면 두 후보 weight .5를 유지했다.

이번 구조 bank는 모든 4 candidate와 현 evidence를 각 decision마다 전수 재평가한다. 따라서 fixed grammar score table과 규칙 기반 hysteresis policy로 재표현 가능하다. 후보 탐색 자체를 자율 지식 생성으로 과장하지 않는다. 별도 추가 후보의 생성 grammar, 실제 novelty/penalty selection, proposal provenance, structure-to-outcome decoder와 E/R neural integration, validity/independence 및 causality의 정당성은 미해결이다. P15–P18 전체를 충족하지 않는다.

## 5. 실제 검증 및 실패 기록

[코드](../research/reference/math-parallel-pilot-v0.2.mjs), [초기 실행](../research/results/math-parallel-pilot-v0.2-initial.json), [최종 실행](../research/results/math-parallel-pilot-v0.2.json). 초기 9/10 pass: unpublished cutoff 검사에서 실제로 이미 published인 l.size-1을 사용했다. 또한 EXIT=log 2가 complexity penalty와 같아서 withdrawal 예제가 round-off에 민감한 경계에 놓였다. rejection fixture를 실제 unpublished cutoff=0으로 수정하고 EXIT=.5 log 2 및 명시적인 decision slack으로 후보 정책을 변경했다. 변경 전 결과를 보존하고 경계 tie 검사를 추가했다. 최종 11/11, 선택 finite differences 12, ordered replay comparisons 6, V8 실제 저장소 source bodies 실행. 독립 Node CI는 후속 확인한다.

A와 B는 이번에 서로 다른 목적의 mathematical fixtures를 수행했다. 동일 성능 benchmark의 수치라고 비교하지 않는다. 이전 AB-001의 paired correction은 보존한다. 다음은 A의 실제 frozen gate/validation 및 objective 후보의 공정 비교 계약, B의 가설 score-to-prediction, 정보량과 근거 의존성, 표현 대안 및 proposal provenance의 상세 설계이다. **M3 미종료.** 실제 fitting, M4 efficacy 또는 연구 신규성 결론은 아직 없다.


## 독립 Node CI 확인

[GitHub Actions run 46122733542](https://github.com/JDeun/relational-tool-memory/actions/runs/46122733542), commit `554f93c19032d395bac5891d472ce2b94305d28d`, job `140910549159`: completed/success. 기존 13개 및 신규 Parallel memory-dependence and structure revision pilot를 포함한 14개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.2-ci.json). 최초 실패 및 수정 전후 V8 결과를 보존한다. 실제 학습, 인과 발견, 효용 또는 M3 완료의 증거가 아니다.
