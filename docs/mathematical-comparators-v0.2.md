# RTM v0.2 유한 대조군·역미분·계산 예산 계약 — G04/G05

2026-11-28. [수학 v0.2](mathematical-design-v0.2.md), [표현력 T12/T13](mathematical-expressivity-v0.2.md), [최적화](mathematical-optimization-v0.2.md), [정보 가용성](mathematical-admission-v0.2.md)의 보충. G04/G05의 유한 용량 비교 정의와 계산 검증을 다룬다. 모델 학습·M4 데이터 생성·효용 실험은 수행하지 않았다.

## 1. 비교할 가설과 고정 정보

RTM E+R의 함수 집합은 충분한 용량의 query-conditioned hierarchical set map에 포함된다(T13). 따라서 명시 relation slot의 귀납 편향이 동일 정보/비용에서 효율적이라는 **실험 가능 가설**을 비교한다. 표현력 전체의 우월성이나 신규성 주장이 아니다.

각 모델의 query와 공통 admissible history는 동일한 frozen view에서 제공한다. query group, support group, missing/OOV, prior, outcome label space, support cap 256, probability floor mixture $\kappa=.01$, smoothing epsilon .25를 공유한다. group 분모는 common support에서 $w_i=1/|G_{g(i)}|$. 모델이 선택적으로 일부 근거에 낮은 weight를 주더라도 나머지에 다시 정규화하여 독립 정보량을 부풀리지 않는다. 학습 목적은 동일한 group-weighted NLL과 $\lambda_2=10^{-4}$의 parameter-count-normalized L2. query label은 score 계산에만 들어가며 support에 소급하지 않는다.

이번 executable witness는 **고정된 수학 fixture**를 직접 받아 비교한다. 이미 검증된 Ledger의 view/label cutoff와 실제 training artifact의 binding, family/episode partition 및 call budget는 G01의 잔여 작업이다. raw tensor caller의 진위를 검증했다고 주장하지 않는다. model code의 input validator는 범주/shape/finite/domain을 확인한다.

## 2. 아키텍처와 파라미터

ER은 기존 E/R의 계산 그래프를 유지한다. EG는 E와 query-conditioned generic branch, EG4는 동일 수의 parameter를 위한 제한 bias variant. E, R, H는 각각 단일 memory branch 및 head-only의 자연 ablation과 width control이다. H 모드는 hidden width의 기호 H와 구분한다.

$$
b_i=\exp(k_q^\top k_i/\sqrt{32}),\quad
m_E={\sum_i w_i b_i u_i\over .25+\sum_i w_i b_i},
$$

$$
v_i^G=\tanh(A_2\tanh(A_1[u_i;k_i;k_q]+b_1)+b_2),\quad
m_G={\sum_i w_i b_i v_i^G\over .25+\sum_i w_i b_i}.
$$

generic branch는 96→15→32 MLP이며 동일한 E affinity/denominator를 공유한다. pair slot이나 명시 pair signature는 없다. 숨은 bias의 첫 4개만 trainable인 EG4는 11개를 0으로 상수화한다. EG와 EG4가 동일한 parameter subspace(11개 bias=0)에서 forward와 공통 좌표의 **data gradient**가 일치함을 검증했다. 서로 다른 총 파라미터 수로 정규화한 regularizer까지 동일하다는 뜻은 아니다. EG4의 제약이 모델 용량을 바꿀 가능성이 있어 full-bias EG를 함께 보존한다.

E/R 단일 branch는 사용하지 않는 branch의 trainable tensor를 삭제하고 gate 및 output projection 입력을 32로 줄인다. R-only는 query key는 계산하지만 사용하지 않는 per-item E key는 만들지 않는다. H는 memory key/value, gate, output projection 자체를 제거한다. memory path가 꺼질 때의 residual identity는 동일하다. 자연 ablation과 width-matched control을 각각 비교하고 파라미터 차이와 hidden width 차이를 숨기지 않는다.

| 모델 | width | trainable count (각 vocabulary size=4) |
| --- | ---: | ---: |
| ER | 64 | 19,002 |
| EG | 64 | 19,013 |
| EG4 | 64 | 19,002 |
| E | 64 | 14,966 |
| R | 64 | 16,922 |
| H | 64 | 5,861 |
| E | 91 | 19,070 |
| R | 78 | 19,050 |
| H | 215 | 18,998 |

9개 구성이다. V_j가 다르면 모든 count에 $8\sum_j V_j-288$을 더한다. 기존 4-category fixture뿐 아니라 다른 vocabulary sizes와 category 4/5/6을 실제 forward/backward에서 확인했다. 구현 reference는 V_j∈[2,4096], width≤215라는 유한 범위를 사용한다. 이 상한은 새로운 연구 후보의 구현 domain으로 선택한 것이지 실제 open-vocabulary LLM 지원의 검증은 아니다.

같은 폭의 비교군은 동일한 feature 및 shared block dimension/architecture를 가진다. 검증 fixture는 shared block을 같은 deterministic 함수로 초기화한다. 실제 fitting은 같은 seed family와 명세의 small nonzero uniform initializer를 고정해야 하며, 이번 sinusoidal fixture 값을 학습 초기값 선정 결과로 사용하지 않는다.

## 3. 비신경망 대조군

공통 view $A_q$에서 known field의 정확 일치 수를 $s_i=\sum_j \mathbf1[x_{ij}=x_{qj},\ x_{ij}\ge2,\ x_{qj}\ge2]$라고 한다. $P=36,J=9$이다. prior, exact, marginal, interaction 및 retrieval을 다음 weight로 정의한다.

$$
c_y^{(B)}=\sum_{i\in A_q}w_i a_i^{(B)}\mathbf1[Y_i=y],
\qquad
p_y^{(B)}={\lambda p_{0,y}+c_y^{(B)}\over\lambda+\sum_{y'}c_{y'}^{(B)}}.
$$

| 대조 | $a_i^{(B)}$ |
| --- | --- |
| prior | 0 |
| exact | $\mathbf1[s_i=9]$ |
| marginal | $s_i/9$ |
| interaction | $\binom{s_i}{2}/36$ |
| retrieval | $(s_i/9)\mathbf1[i\in \mathrm{Top8}(s),s_i>0]$ |

retrieval tie는 canonical common-view row order를 사용한다. $\lambda=1$은 reference 기본값이다. 선택 subset의 분모를 다시 세는 이전 exact-subset baseline과는 달리 **공통 support 분모**를 유지하는 별도 후보이다. missing outcome은 해당 class count에 추가하지 않고 missing mass로 별도 기록한다. not-ready query는 prior로 돌아가고 실제 policy는 기권해야 한다. retrieval K=8은 수학 후보로 고정했으며 성능으로 고른 값이 아니다. 통계 대조군에 대한 계산 시간/공정 비용 profile 및 threshold grid는 후속 공통 artifact 계약에 남는다.

## 4. 순전파·역전파 실제 검증

[math-comparators-v0.2.mjs](../research/reference/math-comparators-v0.2.mjs)는 기존 [vector primitives/optimizer](../research/reference/math-backward-v0.2.mjs)의 함수 본체를 변경하지 않고 ESM export만 확장하여 사용한다. 모든 변형의 수식을 별도의 공통 graph로 구성한다. vector reverse VJP와 스칼라 primitive tape의 모든 gradient coordinate를 대조한다. 두 경로는 아키텍처 graph와 안정 activation 수식 일부를 공유하므로 모든 가능한 명세 오류에 대한 독립 proof가 아니다. generic readout 자체는 별도의 직접 수치 합산으로도 비교한다.

| 검증 | 실제 결과 |
| --- | ---: |
| 모델 layout별 전체 gradient 비교 좌표 | 151,884 |
| 최대 absolute vector/scalar gradient discrepancy | 1.1102230246251565e-16 |
| grouped objective 최대 차이 | 0 |
| 각 parameter block에서 data gradient가 활성인 좌표의 finite difference | 78 |
| 최대 absolute finite difference discrepancy | 3.752024385628161e-11 |
| 기존 ER objective gradient와 공통 graph의 차이 | 0 |
| 독립 generic pooling 직접 계산 | 2 cases |
| shape-only planner 대 실제 instrumented graph 대조 | 21 cases |
| 전체 | 12/12 test groups |

전체 coordinate를 각각 finite-difference한 것은 아니고 9개 layout의 전체 reverse gradient 비교와 78개 선택 좌표의 finite difference다. 각 fixture의 모든 parameter block에 적어도 한 개의 nonzero data gradient를 확인했다. 초기 가변 vocabulary fixture는 크기 3인 field에 category 3을 넣어 1개 test가 실패했다. 범위를 수정하고 역사적 4-category domain을 넘어가는 별도 fixture 및 실제 objective budget 경계 검사를 추가한 후 최종 12/12가 통과했다. 실패 기록도 [결과 JSON](../research/results/math-comparators-v0.2.json)에 남겼다.

## 5. 모델 계산량의 의미 — parameter matching과 구별

dense MAC만 계산하면 기존 ER R-specific affine은 $36(8\cdot32+41\cdot32)=56,448$ MAC/query, EG generic affine은 $1,920N$ MAC/query. 여기서 N은 ready query의 admissible support rows. 단독 branch affine만의 교차점은 N=29.4이며 전체 연산 교차점이 아니다. R의 pair 거리/embedding interaction/aggregation과 slot affinity, G의 activation 및 per-item pooling, 공통 encoder/head 및 backward 연산은 별도이다.

### 5.1 결정적 shape-derived work ledger

공통 graph의 각 primitive에 대해 다음 구조적 계수 벡터를 정의한다.

- forward/backward MAC (한 multiply-add를 2 basic arithmetic equivalents로 계산).
- forward/backward basic scalar events (addition/subtraction/multiplication/division/declared comparison 및 activation 도함수의 기본 계산).
- forward/backward special scalar events (exp, tanh, log 등의 수학 함수 호출, 안정 activation의 slope 계산 포함).
- forward copied lanes 및 backward scatter lanes는 별도 기록. scatter-add의 arithmetic은 basic에도 포함한다.

구체 primitive pricing은 witness의 opCost에 있다. 예를 들어 dense affine $d\to o$는 forward $do$ MAC, backward $2do$ MAC 및 bias gradient accumulation; dot은 forward d MAC 및 reverse 2d MAC; tanh는 forward d special, 안정 slope 계산을 reverse special/basic으로 계수한다. 이는 계산 그래프의 명시적인 **논리적 산술 proxy**이지, 실제 JavaScript 실행 명령어 수/CPU FLOPs/GPU kernel launch/latency/메모리 traffic의 정확한 계수가 아니다. 상수 계산, 조건 검사, grouping/hash, parameter allocation, view construction, AD tape overhead, host scheduling은 완전히 계수하지 않는다. VJP graph의 constant/dead branches까지 현재 계수 규칙에 포함하며 최적화 compiler의 dead-code elimination을 가정하지 않는다.

cost proxy는 다음과 같이 선택한다.

$$
U=2(M_F+M_B)+(A_F+A_B)+8(S_F+S_B).
$$

special event의 8이라는 가중치는 이번 수학 검증용 고정 회계 규칙이지 특정 hardware에서 측정한 상대 비용이 아니다. lane counts와 raw event components를 따로 보존하며 최종 비교에서는 coefficient 변경 sensitivity와 실제 inference/training wall-clock 및 memory profiling을 분리해야 한다. shape-only planner는 값 대신 dimensions만 흘려보내며 실제 vector graph와 같은 branch/mask/group shape에 대해 동일 비용 벡터를 생성한다. full objective는 labeled query마다 graph를 평가하며 group weighted loss와 L2 dot, gradient 합산·정규화의 계수 규칙도 포함한다. 따라서 아래 표는 **단일 labeled-query objective**이고 순수 prediction-only inference MAC이 아니다.

| support N (all fields known) | ER forward U | EG forward U | EG4 forward U | ER gradient U | EG gradient U | EG4 gradient U |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 209,046 | 68,164 | 68,142 | 678,989 | 225,322 | 225,245 |
| 1 | 225,853 | 83,599 | 83,592 | 734,482 | 273,754 | 275,166 |
| 4 | 275,470 | 129,100 | 129,138 | 898,189 | 416,278 | 422,157 |
| 16 | 473,938 | 311,104 | 311,322 | 1,553,017 | 986,374 | 1,010,121 |
| 32 | 738,562 | 553,776 | 554,234 | 2,426,121 | 1,746,502 | 1,794,073 |
| 64 | 1,267,810 | 1,039,120 | 1,040,058 | 4,172,329 | 3,266,758 | 3,361,977 |
| 128 | 2,326,306 | 2,009,808 | 2,011,706 | 7,664,745 | 6,307,270 | 6,497,785 |
| 256 | 4,443,298 | 3,951,184 | 3,955,002 | 14,649,577 | 12,388,294 | 12,769,401 |

값은 실행한 shape planner의 실제 output이다. 큰 N의 표 전체가 실제 수치 forward/backward의 full-size timing 측정인 것은 아니다. ER/EG/EG4의 동일 parameter 수 또는 near-match는 동일 U를 의미하지 않는다. generic EG4의 고정 bias 처리도 별도 graph event를 만들 수 있다. 비교 결과를 미리 선택하지 않는다.

## 6. 동일 계산 예산과 optimizer 계약

고정 training query/view를 각각의 모델에 입력하고 shape planner로 forward-only objective cost F 및 gradient objective cost G를 산출한다. 모든 구성은 동일 group-weighted objective, projected box, initial step 1, halving 1/2, 최대 halving 40, 최대 128 gradient evaluations, unit-step projected-gradient residual tolerance 1e-7를 공유한다. 최대 forward trial evaluations는 $128\cdot41=5248$이다. 이전 명세의 128 accepted-iteration budget과 달리 여기서는 **gradient attempts** 자체도 cap한다. 종료/기권을 보수적으로 세는 비교 후보의 명시적 변경이다.

공통 budget cap B에서 모든 attempted objective/gradient evaluation 직전에 각각 F/G를 reserve한다. line-search에서 거절된 trial도 비용을 소비한다. 비용을 초과하는 evaluation은 호출하지 않고 이전 accepted parameter를 유지하며 budget_exhausted로 끝낸다. invalid objective와 budget exhaustion, numerical stationarity는 다른 종료 상태다. actual graph work가 계획과 다르면 실패로 처리한다. 해당 비교의 work meter는 data/params의 내용 해시를 인증하지 않으므로 동일 immutable batch 및 model layout에 binding하는 별도 artifact가 필요하다.

실제 비교 전 candidate cap grid를 frozen ER training batch의 비용으로 정의한다.

$$
B_{\rm ref}=128(F_{ER}+G_{ER}),\qquad
B_j=\lfloor b_jB_{\rm ref}\rfloor,\quad
b_j\in\{1/4,1/2,1\}.
$$

이는 128개의 gradient/한 trial per gradient를 비용 기준으로 삼은 **후보 규칙**이다. 41번의 모든 trial을 허용한다는 뜻은 아니며 동일 수락 iteration을 강제하지 않는다. actual fixed training batch를 만들거나 B_j를 최종 수치로 preregister하지 않았다. fixture의 계산값은 70485760, 140971520, 281943040 work units였다. 이 숫자를 실제 실험 cap으로 사용하지 않는다. 비교는 (i) 같은 최대 gradient/forward 평가 수, (ii) 동일 U cap, (iii) raw component 및 실제 시간/메모리의 Pareto 보고를 각각 구분한다.

실제 witness에서 ER/EG/EG4의 full-dimensional objective/gradient 한 번을 평가할 예산만 주었을 때 다음 trial은 실행되지 않고 기존 parameters가 유지됐다. 1차원 quadratic에서는 거절된 trial의 비용을 부과하여 중간 종료하는 경우와 수락 조건을 통과하는 경우를 확인했다. 이 검증은 optimizer 계약 확인이지 training convergence 또는 model utility 비교가 아니다.

## 7. M3 종료 전 잔여 조건

G04/G05의 수학적 유한 대조군, active parameter count, reverse gradient, shape-derived cost와 capped evaluation 계약을 확보했다. 현재 결과에서 RTM의 실제 학습 효율이나 신규성을 결론내리지 않는다.

- G01: source/capture 진위·global split/call budget, immutable training/validation label cutoff 및 view/parameter/seed/config artifact binding; 모델별 training batch 동일성을 검증.
- G03: 실제 E/R neural coefficients에서 exact-dyadic oracle을 구성하여 correction/replay·dependency version·전체 probability 변화를 대조하고 whole-network 수치오차 범위를 감사. 새 comparator 경로는 그 자체로 exact accumulator 통합을 의미하지 않음.
- G06: 실제 model support-mass/missingness gate, fixed multi-model/threshold grid 및 uncertainty 계산 연결; IID cluster assumption 및 최종 평가 estimand.
- G08/G09: 근접 문헌 수식/구현 비교, 후보의 원래 P01~P23 범위/장기 hypothesis discovery 처리와 통합 수학 명세 최종 감사·동결.
- 실제 cost profile, cap 및 초기화/학습 설정 선택·동결은 M3 안에서 완료하고 holdout 효용 결과를 보지 않는다. M4 dataset generator/학습/benchmark는 아직 금지한다.

결과: [math-comparators-v0.2.json](../research/results/math-comparators-v0.2.json). 직접 V8 실행 증거를 보존하며 독립 Node CI는 별도 확인 기록을 추가한다.


## 독립 Node CI 후속 확인

[GitHub Actions run 46117542430](https://github.com/JDeun/relational-tool-memory/actions/runs/46117542430), 검증 대상 commit `5ca6484586950ca21d3ea255f481cf4e39071886`, job `140894623838`: completed/success. 기존 10개 및 신규 Finite comparators and matched compute budget를 포함한 11개 검증 step이 모두 성공했다. [CI 기록](../research/results/math-comparators-v0.2-ci.json). 최초 V8 JSON을 유지한다. 이 확인은 학습·효용·M3 완료의 증거가 아니다.
