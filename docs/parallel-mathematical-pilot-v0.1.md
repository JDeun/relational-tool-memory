# RTM 병렬 수학 탐색 001 — A 퇴화 반례, B 지속 상태 및 경쟁 가설

2026-11-28. 사용자 방향: 양쪽의 실험을 진행하고 기록을 계속 보존한다. [병렬 계획](parallel-research-tracks-v0.1.md), [Track A #14](https://github.com/JDeun/relational-tool-memory/issues/14), [Track B #15](https://github.com/JDeun/relational-tool-memory/issues/15). **M3의 고정 수학 fixture 실험**이다. 정식 M4 dataset, parameter fitting, held-out efficacy, 인과 식별은 수행하지 않았다. 원문/개념 v0.3과 A의 기존 수학 명세는 유지한다.

## 1. 실험 설계 및 공통 입력

실행 기준: commit 09ca049b0e062b56f344d912b28e3c11ec1a6ab9. 기존 MathLedger, vectorForward 및 grouped statistical comparator를 사용한다. fixture의 9개 categorical field는 각 vocabulary size 4, 기존 A는 19,002 파라미터와 36 pair slots이다. A의 수치는 고정된 deterministic sinusoidal parameter의 결과이며 훈련하지 않았다.

공통 ledger에는 source/target/auxiliary 및 scope-incompatible 도구의 immutable pre-action capture, 서로 다른 환경/버전, 동질 retry group, 누락 조건 및 outcome, 유효기간, 늦게 도착한 관측을 포함한다. 모든 질의는 historical capture에 대한 MathLedger의 동일 broad admissible view를 사용한다. 최초 paired query는 5개 관측을 허용하고 2개는 exact tuple이다. 부적격 기록은 B의 저장 상태에 있어도 read에서 제외한다. 이는 수작업 수학 fixture이며 held-out family benchmark, 실환경 표본 또는 통계적 검정이 아니다.

## 2. A-001: memory bypass와 representation collapse

기존 fusion:

$$
\tilde h=h+g_q W_o[m_E;m_R].
$$

W_o=0이면 메모리 값과 무관하게 $\tilde h=h$. loss의 memory-exclusive parameters에 대한 data gradient는 chain rule에 따라 0이다. projection 자체의 derivative는 nonzero일 수 있고, shared embedding/head의 gradient나 L2 regularizer를 여기에 포함하지 않는다. 따라서 해당 상태가 모든 파라미터의 stationary/global optimum이라고 결론 내리지 않는다. 다만 원래 NLL이 memory usage를 보장하지 않는 명시 반례다.

실제 fixture에서 E와 R readout은 모두 nonzero이고 지원 관측은 5개다. W_o만 0으로 둔 경우:

| 측정 | 결과 |
| --- | ---: |
| 메모리 있음 vs 없음의 확률 최대 차이 | 0 |
| 8개 memory-exclusive block의 최대 data gradient | 0 |
| projection W_o의 최대 data gradient | 0.06262763100226916 |

A-002에서는 모든 categorical embedding을 0으로 설정한다. 서로 다른 두 완전 known query는 동일 mask, 동일 embedded input 및 같은 admissible support를 얻는다. pair signature도 모두 같으므로 distance 기반 assignment는 같은 known-pair mass를 갖는다. 결과 확률 및 관계 mass의 최대 차이는 모두 0이었다. collapse가 optimizer의 필연적 귀결이라는 뜻은 아니며, 허용된 parameter domain 안에 존재하는 구분 실패 사례다.

A-003은 원래 nonzero fixture의 관측 정정에 대한 sensitivity 확인이다. 수정 전후 query feature 및 support logical identities를 유지하고 기록된 status 한 개만 수정한다. 최대 확률 변화 0.00007411974749085837, 과거 capture의 확률은 동일하다. 변화량이 작다는 것만으로 학습 효용이나 실제 실패를 평가하지 않는다.

## 3. B-001: 지속적 관계 상태의 최소 후보 (B1)

원래 구상(T16/T21/T23/T25/T31)의 경험 보존·관계 지식·근거 갱신 요구를 대상으로 한다. explicit relation postings를 첫 제한적 reference로 선택했다. latent persistent state, hybrid, graph 또는 Bayesian model은 결정하지 않았다. 이 선택은 기존 statistical baseline과의 동등성을 검증하기 쉬운 후보이며 원래 연구 전체의 구현이 아니다.

query가 알려지기 전 prefix c의 active observations를 vocabulary 기준으로 encode한다. 각 group g와 공개 known field cell $b$에 대해 relation postings를 저장한다. $b$는 singleton $(j,x_j)$ 또는 unordered pair $(j,x_j,k,x_k)$이다.

$$
K_c(g,b)=\{(\operatorname{revision}(i),y_i):i\in E_c,\ g(i)=g,\ b(x_i)=1\}.
$$

관측 원본은 ledger에 별도 남기고, null label도 기록한다. group bank는 contributor identity/feature/outcome과 relation cell index를 보유한다. query는 consolidate의 입력이 아니다. 동일 vocabulary/manifest에서 변경된 group만 재구성하고 제거된 group은 폐기한다. 전체 prefix scan과 canonical fingerprint 비교를 하므로 효율 향상을 주장하지 않는다. active observation과 public pre-context만으로 형성된 명시적 상태이지 실제 causal hypothesis graph나 학습된 신경망 지식은 아니다.

Read에는 기존 MathLedger의 historical view $A_q$를 사용한다. 초기 bank는 q capture 직전 prefix에서 생성되며 read는 cutoff+1인 해당 query만 허용한다. query event가 새로운 observation을 생성하지 않으므로 이 방식으로 동일 정보집합을 얻는다. query 이후 correction이나 future state로 과거 query를 읽는 것을 거부하며 원래 prefix에서 재구성한다.

scope/validity/partition/group exclusion의 영향을 고려하지 않고 모든 persistent cell의 총합을 사용할 수는 없다. $G_g(q)$는 현재 admissible group rows, $n_g=|G_g(q)|$이다. 저장된 matching postings와 eligible revision ID의 교집합만 사용한다.

$$
c_y^B(q)=\sum_{g:n_g>0}\frac1{n_g L}
\sum_{b\in B(q)}\sum_{(i,z)\in K_c(g,b)}
\mathbf1[i\in A_q]\mathbf1[z=y],
$$

singleton이면 $L=9$, pair면 $L=36$. $B(q)$는 q의 known matching cells이며 not-ready query에서는 empty다. positive prior smoothing은 $p_y=(p_{0,y}+c_y)/(1+\sum c)$로 둔다. 누락 outcome은 missing mass로 분리한다.

**T20 — 동등성 및 수정 계약.** 동일 A_q와 vocabulary에서 query와 일치하는 known field 수 s_i에 대해 singleton match count는 s_i, pair match count는 s_i(s_i−1)/2다. 합의 순서를 바꾸면 위 $c_y^B$는 기존 query-time marginal/interaction comparator와 실수에서 동일하다. 고정 prefix에서 changed-group bank replacement를 전체 group mapping의 direct build와 비교하면 unchanged group은 내용 동일, changed group은 새 rows로 deterministic build, 삭제 group은 제외된다. 따라서 canonical state는 full consolidation과 같다. 이 정리는 query-independent storage가 새로운 추론 능력을 보장하지 않음을 보여준다.

초기 상태: 7개 group, group별 relation cell 총 306개, postings 351개(공통 read는 5개 행). 서로 다른 query에서 state identity가 동일했다. 6개 순차 snapshot(초기, status correction, group move, expiry, delayed ADD, RETRACT)의 변경/재사용 group 및 결과를 기록했다. expiry에서 bank 자체는 변하지 않지만 read의 admissibility가 바뀐다. 과거 snapshot 재생 및 future bank의 과거 query 사용 거부를 검사했다. 기존 actual Cmp.stats와 16회 marginal/interaction comparison, 최대 coordinate discrepancy 3.3306690738754696e-15. **B1은 독립적으로 유지하는 관계 상태의 최소 실현이며 이 제한된 예측기는 교차조건 통계의 materialization과 수학적으로 동등하다.** 독립 신규성 또는 우수한 학습 효율의 근거가 아니다.

## 4. B-002: 경쟁하는 예측 가설의 점수 재평가 (B2 첫 witness)

T31의 인증/네트워크 사고실험에서 출발하되 원인 식별 문제로 과장하지 않는다. 고정 source tool/version/environment cohort와 사전 정의한 두 후보 $H_A$ (auth invalid이면 failure status 예상), $H_N$ (network offline이면 failure status 예상)을 사용한다. 실패 예상 label은 OTHER_ERROR, 성공 예상 label은 OK. 각 후보는 예상 label에 .8, 나머지 4 label 각각 .05를 준다. 초기 prior .5/.5. outcome 없음 또는 두 필수 context 중 하나 missing은 scoring에서 제외하되 원본 group denominator를 유지한다.

$$
L_h(c)=\log(1/2)+\sum_g\frac1{|G_g|}\sum_{i\in G_g,\ known}\log p_h(y_i\mid x_i),\quad
s_h=\operatorname{softmax}(L)_h.
$$

cohort의 현재 유효 시간은 prefix 마지막 commit 시점이며 train observation만 사용한다. 이 witness는 query와 독립적인 full scoring replay다. 그룹 평균 log-score는 generalized evidence score로, IID/정규화된 group likelihood가 없는 상황의 일반 Bayesian posterior가 아니다. 두 rule이 실제 원인이라는 주장도 하지 않는다. 가설 추가·생성, 점수에서 구조를 변경하는 policy와 neural read에의 통합은 미구현이다.

| 상태 | 인증 조건 rule | 네트워크 조건 rule |
| --- | ---: | ---: |
| 초기: 관측상 두 rule이 동치 | 0.5 | 0.5 |
| auth valid / network offline에서 OTHER_ERROR 관측 ADD | 1/17 | 16/17 |
| 동일 관측의 status 기록을 OK로 CORRECT | 16/17 | 1/17 |
| 잘못된 관측 RETRACT | 0.5 | 0.5 |

결과: 처음 구별 불가능한 경우 점수는 그대로 유지됐고, 새로운 구별 관측의 추가 시 원래 유효한 contributor는 그대로 남았다. 정정 후 이전 observation revision은 active scoring에서 제외됐고, 철회 후 원래 점수로 돌아왔다. 예전 prefix의 점수도 유지됐다. 16:1 ratio는 해당 fixture에 정한 likelihood의 계산 결과이지 실제 인증/네트워크 원인의 확률이 아니다. 동질 retry는 하나의 group 평균을 사용한다. hypothesis 선택/구조 발견 및 정보량·독립성의 최종 모델은 남아 있다.

## 5. A/B 공통 query paired correction

같은 fixture에서 q0와 q1의 feature, prior, 동일 5개 logical contributor 및 scope를 고정한다. good1의 OK를 OTHER_ERROR의 good2로 정정했다. B는 q capture 전에 consolidate, A는 기존 실제 forward. [결과 JSON](../research/results/math-parallel-pilot-v0.1.json)에 사용한 exact revision IDs 및 두 확률 벡터를 기록했다.

| 지표 | A fixed neural | B fixed count |
| --- | ---: | ---: |
| 정정 전후 최대 확률 변화 | 0.00007411974749085837 | 0.3050847457627115 |
| 과거 query 재현 | 동일 | 동일 |

이 차이는 **sensitivity**이다. A는 arbitrary fixed parameter, B는 단순 positive-smoothed count이고 예측 calibration 및 training budget이 다르다. B의 변화량이 크다는 이유로 B를 우승자로 선택하지 않는다. paired query의 실제 결과는 평가하지 않았으며, 효과 크기/정확도/통계적 유의성의 증거가 아니다.

## 6. 결과 보존과 후속

[코드](../research/reference/math-parallel-pilot-v0.1.mjs), [실행 JSON](../research/results/math-parallel-pilot-v0.1.json), [실험 등록부](../research-history/parallel-experiment-register.md). 실제 V8에서 7/7 test groups, 기존 통계 comparator 대조 16개 및 6 snapshot transition을 검증했다. 최초 실행에서는 adapter의 중복 Old 선언 때문에 시작 전에 중단됐다. 이를 수정한 후 6/6, 추가 paired case 포함 최종 7/7로 통과했다. 이는 수학 fixture 실행이며 독립 Node CI 결과는 별도 기록한다.

A의 memory bypass/embedding collapse는 확인된 수학적 한계, 발생 빈도나 학습 실패는 미검증. B1은 단순 persistent count와 동등한 반증 결과를 인정한다. B2는 고정 가설 점수의 제한적인 witness이며 구조 발견/신경망 지식 통합이 아니다. 다음 A는 G06 gate, frozen model/capture 및 학습 목적의 퇴화 대응 후보를 검토하고, B는 다양한 표현 대안·경쟁 가설/구조 제안과 evidence weighting의 수학 계약을 구체화한다. 양쪽 M3 종료 기준을 유지하며 M4 학습/held-out efficacy를 시작하지 않는다.


## 독립 Node CI 확인

[GitHub Actions run 46121968750](https://github.com/JDeun/relational-tool-memory/actions/runs/46121968750), commit `c59fb965ebcfc85ab466b9de3864adec748ab9b6`, job `140908230193`: completed/success. 기존 12개 및 신규 Parallel A and B mathematical pilot를 포함한 13개 검증 step 모두 success. [CI record](../research/results/math-parallel-pilot-v0.1-ci.json). 최초 V8 실행 결과를 보존한다. 이는 fixed mathematical fixture의 독립 실행이며 실제 모델 학습·효용·인과 식별·M3 완료의 증거가 아니다.
