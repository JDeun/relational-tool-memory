# RTM 병렬 수학 탐색 007 — 정보량, 신뢰도, 의존성 클러스터와 내부 tensor 갱신

2026-11-28. 기준 commit f42aff3db11829fca6f2cd4c3a175bce7955365a. [개념 v0.3](concept-freeze-v0.3.md) P17 및 P03/P06/P07/P09/P15/P18/P19, [탐색 005의 정보량](parallel-mathematical-pilot-v0.5.md), [탐색 006 neural B](parallel-mathematical-pilot-v0.6.md)의 후속. 사용자 방향에 따라 A/B 모델 내부 memory writer/read의 evidence weighting을 별도 정식화한다. **M3 고정 수학 fixture**이며 실제 training, LLM 실행, held-out accuracy, 자율 dependence discovery, M4–M6 진입 또는 최종 설계 동결이 아니다. 기존 후보와 결과를 유지한다.

## 1. AB-008 / T34 — 놀라움, 정보량 및 중복 관측

원래 P17은 반복 횟수 자체보다 정보량과 관측의 독립성을 고려한다. 다음 개념을 구분한다.

- surprisal $-\log p(y|x)$: 특정 결과의 낮은 예측 확률.
- predictive hypothesis information: 선언된 경쟁 예측 모형의 혼합분포에서 관측으로 구분 가능한 기대 정보.
- conditional redundancy: 이미 얻은 관측을 조건으로 새 관측이 더하는 정보.
- source reliability 및 evidence dependence: 관측 출처와 데이터 생성 과정에 대한 별도 가정/검증 대상.

고정 predictive law $\pi_h,p_h(y|x)$에서

$$
I(H;Y|x)=\sum_h\pi_hD_{\mathrm{KL}}(p_h(\cdot|x)\Vert\bar p(\cdot|x)),\quad
\bar p=\sum_h\pi_hp_h.
$$

이는 mutual information이며 $0\le I\le H(\pi)$. 일반적으로 outcome이 드물다는 사실은 competing hypotheses를 구별한다는 뜻이 아니다. $p_h$가 모두 같은 분포면 I=0이다. 관측된 y로 정보를 계산하여 같은 y의 증거 강도를 사후적으로 증폭시키는 정책은 이번 후보에서 사용하지 않는다. 이것은 원래 증거가 부족한 경우에도 미래 outcome을 미리 알 수 없다는 경계를 유지하기 위함이다.

T34: joint predictive law가 선언되어 있을 때

$$
I(H;Y_1,Y_2)=I(H;Y_1)+I(H;Y_2|Y_1).
$$

이는 KL의 log-ratio를 factorization한 결과다. $Y_2=Y_1$인 literal duplicate이면 $P(Y_2|H,Y_1)=P(Y_2|Y_1)$이므로 두 번째 conditional information은 0이다. $Y_1,Y_2$가 H에 조건부 독립이라고 해도 주변분포에서 독립이라는 뜻은 아니다. 그 경우 추가 information은 첫 관측 후 posterior/predictive law에 의해 달라진다. 독립성 및 정보량을 단순히 row count로 치환하지 않는다.

2개 equally probable binary hypotheses, 각 sensor가 H를 .9 확률로 맞히는 declared toy joint law의 모든 8개 (H,Y1,Y2) cell을 열거하였다.

| 경우 | 첫 관측 I | 두 관측의 joint I | 추가 conditional I |
| --- | ---: | ---: | ---: |
| Y2=Y1 | 0.3680642071684971 | 0.3680642071684971 | 0 |
| H에 조건부 독립인 두 sensor | 0.3680642071684971 | 0.5143747205871431 | 0.14631051341864582 |

단위 nats. 같은 .01 희귀 사건 forecast에서는 surprisal=4.605170185988091, distinguishing I=0. 현재 가중치 후보는 아래의 **고정 marginal expected information**을 사용한다. 이 toy conditional-law 결과를 실제 conditional posterior, redundancy detector 또는 learned information gain의 구현이라고 해석하지 않는다. 새 가설을 추가하거나 prior/forecast를 바꿔 information을 재평가하는 방법은 다음 설계 대상이다.

## 2. AB-009 / T35 — 신뢰도·정보량·의존성의 bounded weight 후보

### 2.1 사전 선언 및 가중치

기존 MathLedger의 retry group g는 유지한다. 별도로 동일 manifest의 모든 capture에 대해 잠재 의존성을 선언하는 cluster id d(i), reliability $\rho_i\in[0,1]$를 둔다. fixture에서는 이 표와 mode, 사용할 vocabulary reference 이름 및 forecast rule을 **capture 이전**에 고정한다. 추후 vocab의 실제 revision/domain은 registry에서 읽고 동일 manifest인지 검증한다. 사전 선언은 source가 진실하거나 cluster 간 독립이라는 증명이 아니다. 현재 신뢰도는 학습하지 않은 외부 입력 metadata다. 관측 출처/인과적 의존 관계가 뒤늦게 밝혀지면 별도 policy version 및 replay가 필요하다.

정보량은 현재 B의 실제 활성 hypothesis weight에서 유도하지 않고, 비교 가능한 두 frozen predictive rules(auth invalid / network offline 각각 failure 예상) 및 equal hypothesis weights에서 계산한다. 각 rule은 예상 status에 .8, 나머지 네 status에 .05를 준다. 당시 capture의 public pre-context와 동일 vocabulary에 known인 두 predicate만 사용한다. 결과 label, 미래 query 또는 새로 얻은 observation을 정보량 계산에 쓰지 않는다. OOV/unknown predicate이면 I는 null로 보존하고 weighting floor만 쓴다. 이는 information=0을 식별했다는 뜻이 아니다.

$$
a_i=a_0+(1-a_0)\frac{I_i}{\log 2},\quad a_0=.25,\qquad
w_i=\frac{\rho_i a_i}{|D_{d(i)}|}.
$$

null I에서는 a_i=a0. $D_d$는 해당 read/write view의 eligible cluster rows다. uniform control에서는 a_i=1. reliability나 information이 낮아진 만큼 다른 row로 분모를 재정규화하지 않는다. null outcome도 denominator에 포함하며 value의 missing channel을 사용한다. 동일 capture/revision의 중복 ID는 거부한다. fixture의 사전 정보 모형, floor=.25와 reliability는 가중치 후보를 검증하기 위한 선택이며 실제 target distribution에 대한 calibration 또는 최적 weighting으로 주장하지 않는다.

현재 actual A/B neural graphs는 이 nonnegative fixed weight를 E addressing 및 R assignment의 row multiplier로 공유한다. A는 q별 pair relation, B는 기존 learned prototype assignment를 유지한다. B write에서 a_i는 source capture 조건만으로 정해지므로 future query와 독립이다. 새로운 trainable parameter를 더하지 않아 각 19,002 layout 유지. 모든 weight 및 source metadata는 fixed input으로 취급하고 그 자체로 gradient를 전달하지 않는다. 이전 A/B default graphs를 교체하지 않는다.

### 2.2 불변 조건과 반례

T35: 각 cluster에서 $\sum_{i\in D_d}w_i\le1$이고 total mass $m_w=\sum_iw_i\le\#D$이다. 이는 reliability/importance가 [0,1]이고 denominator가 전체 row 수라는 점에서 즉시 성립한다. A/B의 기존 $0\le b_{ri}\le1/P$ 및 $|u_{ij}|\le1$를 적용하면

$$
|S_{rj}|\le n_r,\quad n_r\le m_w/P,\quad\sum_rn_r\le m_w.
$$

cluster의 모든 row를 같은 배수로 복제하거나 homogeneous identical row를 반복하고 같은 선언 cluster를 유지하면 실수에서 weighted averages는 불변이다. 동일 raw event id 자체의 재시도는 Ledger dedup/identity 계약을 따른다. 여기서 replica fixture는 distinct capture IDs를 가진 동일 관측 값에 해당한다. 다른 retry group id를 부여하더라도 cluster id가 유지되면 homogeneous case의 total mass와 예측이 증가하지 않는다. 그러나 **heterogeneous cluster의 일부 row만 복제하면 평균은 달라질 수 있다.** 또 잘못된 cluster id 선언으로 별도 cluster로 분리하면 total mass가 늘어난다. 두 한계를 실제 graph에서 모두 검증했다. 따라서 이것은 trusted dependency partition 하의 bounded mass 계약이지 dependence estimation의 해결책이 아니다.

| 검증 | A | B |
| --- | ---: | ---: |
| 동일 declared cluster 내 homogeneous retry 추가의 max probability diff | 0 | 0 |
| 별도 cluster로 분리한 동일 관측 추가의 max probability diff | 0.00009105599034059386 | 0.00007295803479956398 |

mass는 1→1 vs 1→2. heterogeneous partial duplication의 B state coordinate max change=0.0030781364157758916. 해당 작은 차이는 정확도 개선/악화를 뜻하지 않는다.

정보량 .39901473881999494 nats의 두 disagreeing 5-class rules에 대해 importance=0.6817424387029087, 일치할 때 .25. reliability=0이면 해당 observation은 memory에 기여하지 않으며 전체 mass=0인 경우 두 graph는 memory-off residual identity를 반환한다. observation outcome의 정정은 value를 바꾸되 사전에 고정한 forecast/importance를 바꾸지 않는 것을 실제 Ledger에서 확인했다. 누락 label을 실패로 취급하지 않는다.

### 2.3 통계적 해석의 경계

weighted known/missing mass $m^w_{\rm known},m^w_{\rm missing}$는 numerical attention/evidence budget으로 사용한다. 이 값을 독립 표본 수 또는 confidence의 denominator로 쓰지 않는다. raw cluster-uniform missingness와 weighted missingness도 구별한다. missing row의 reliability를 0으로 둔 2-cluster fixture에서 raw missing fraction=.5인데 weighted missing fraction=0이다. 따라서 기존 G06 평가 estimand나 gate에서 raw missingness를 가중 결과로 조용히 대체하면 실제 결측을 숨길 수 있다. 최종 policy는 raw/mass/weighted diagnostics를 별개로 유지하고 selective risk는 실제 평가 cluster law에 조건화해야 한다. 이 작업에서 G06 전체를 새 weighting에 연결하거나 info-weighted supervised objective를 채택하지 않았다. 정보량 가중치가 learning/generalization/calibration에 실제 유리한지는 별도 대조 실험이다.

## 3. B-013 / T36 — query-independent per-cluster state와 안전한 부분 read

기존 B fixed-cohort publication은 common query view와 전체 cohort가 정확히 같아야 했다. 이번에는 cluster별 독립 tensor contribution을 사전에 형성하고, 현재 admissible read가 **완전한 stored cluster들의 합집합**일 때 해당 cluster만 merge하는 제한적 후보를 추가한다.

$$
K_c^{(d)}=\left(\sum_{i\in D_d}w_i b_{ri}(u_i,1)\right)_{r=1}^P,\qquad
K_{c,q}=\sum_{d\in \mathcal D(q)}K_c^{(d)}.
$$

각 cluster의 encoded E values/key/weight도 별도 유지한다. B write에는 q가 없다. 동일 cutoff의 immutable train cohort, fixed parameters, preregistered metadata 및 vocab에 의해 cluster tensors를 생성한다. correction/ADD/RETRACT로 cluster의 revision/row membership 및 weights가 바뀌면 그 cluster contribution을 재계산한다. unchanged cluster fingerprint가 같으면 재사용한다. 전체 K는 canonical cluster order에서 다시 합산한다. old publication을 덮어쓰지 않는다.

T36: 동일 frozen parameters/registry/metadata 및 완전한 admitted cluster를 사용하면 각 cluster의 row weights와 terms는 stored cluster와 동일하다. 따라서 cluster tensors의 합은 같은 union을 fresh write한 합과 실수에서 동일하다. floating point에서는 canonical grouped merge와 direct row sum의 연산 순서가 다를 수 있어 finite discrepancy를 따로 기록한다. 중간 total에서 subtraction을 반복하지 않는다. 실제 kernel의 exact real/transcendental 및 모든 dtype의 정밀도 보장이 아니다.

Read는 기존 MathLedger authoritative common view에서 query 자신의 declared dependence cluster 전체를 추가 제외한다. **A도 같은 제한적 view를 사용해야 비교 가능하다.** B read는 실제 pre-query publication(capture cutoff-1)과 policy/vocab binding을 요구한다. admissible cluster가 stored cluster의 일부만 포함하거나 추가 unknown cluster가 있으면 fail closed 한다. group/episode exclusions 및 validity가 바뀔 때 이전의 partial-cluster 평균을 그대로 사용하거나 몰래 재정규화하지 않는다. 완전히 제외된 cluster는 아무 것도 섞지 않고 drop할 수 있다. partial expiry는 republish가 필요하다. 이는 complete-cluster union에서만 유효한 B scope 확장이지 arbitrary subset query, arbitrary family/episode dependency 또는 production cache의 해결이 아니다.

현재 weight metadata는 동일 Ledger에 bind된 메모리 객체로 보존하며, 등록된 vocab 이름과 source descriptor를 사용한다. 실제 source registry의 진위, policy declaration의 durable commitment/hash/signature, time-dependent dependence/reliability revisions, external producer completeness는 미검증이다. 검증 함수의 raw caller rows를 운영 API로 노출해서는 안 되며 actual wrapper는 authoritative cohort/view를 사용한다. 구조적 적격성과 최종 G06 acceptance는 분리한다.

실제 historical B publication 6회(각 1,188 coordinates)에 대해 fresh group write와 비교했다.

| cutoff | 재사용 clusters | 계산 clusters | 제거 clusters | weighted mass |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 0 | 2 | 0 | 0.5 |
| 19 | 2 | 1 | 0 | 1.1817424387029087 |
| 21 | 2 | 1 | 0 | 1.1817424387029087 |
| 23 | 2 | 1 | 0 | 1.1817424387029087 |
| 25 | 2 | 1 | 0 | 1.1817424387029087 |
| 26 | 3 | 0 | 0 | 1.1817424387029087 |

총 7,128 state coordinates, max publication discrepancy=0. fresh direct write/read와의 최대 absolute discrepancy=3.469446951953614e-18. 정정된 capture의 현재 prediction이 달라졌으며(max change=0.00011483521540184283), 과거 publication은 동일했다. whole cluster exclusion, partial group exclusion 거부, whole expiry, partial expiry의 거부/republish 후 read를 확인했다. reference는 전체 cohort scan과 fingerprint, read validation, group merge 및 독립 full oracle을 실행하므로 실제 속도/메모리 이점은 측정하지 않았다. persistent cluster state의 저장량도 단순 global 1,188 tensor보다 커진다.

## 4. 실행 검증 및 비교 계약

[코드](../research/reference/math-parallel-pilot-v0.7.mjs), [실행 결과](../research/results/math-parallel-pilot-v0.7.json), [초기 10/10 결과](../research/results/math-parallel-pilot-v0.7-initial.json). pinned historical A/B equations 및 vector primitives를 재사용해 별도 weighted graph로 실행했다. B v0.6의 함수 본체는 유지하고 필요한 export만 추가했다. uniform single-group-per-cluster control에서 기존 A/B forward/gradient와 max diff=1.734723475976807e-18. 양쪽의 12 parameter block마다 하나의 좌표, 총 24 central finite differences의 최대 오차=1.6533514141103822e-11. 모든 block의 nonzero data gradient를 확인했다. 전체 coordinate independent AD/전체 입력에 대한 proof 또는 학습 수렴이 아니다.

초기 10/10 이후 ledger/vocab binding, raw/weighted missingness, conditional information chain, expiry union 경계를 강화했다. 최종 **13/13 V8**. 실제 Node CI는 후속 확인한다. 증거 정보량과 독립성의 distinction, fixed declared cluster weighting, 두 neural graph와 B의 cluster-safe read를 검증했다. 최종 비교 전에는 original group-only, cluster-only, cluster+information, reliability-only 및 정보 모형의 misspecification/unknown/dependence revision을 포함한 matched controls가 필요하다.

미해결: 실제 independent cluster 및 learned reliability/conditional information의 식별, ambiguous/conflicting evidence와 policy updates, A R-specific utility, B latent slot lifecycle/동적 구조 발견, arbitrary partial cluster admission, actual matched compute/optimizer/data budget, G06 integration/retention, 선행 방법과의 신규성 및 G07–G09 종합 감사. 기존 A/B 수학 후보 및 explicit grammar/repair reference를 유지하며 어느 모델도 동결하지 않았다. **M3 진행 중, M4/M5/M6 차단.**


## 독립 Node CI 확인

[GitHub Actions run 46126097943](https://github.com/JDeun/relational-tool-memory/actions/runs/46126097943), commit `0eaed77f8daa789e68f9c8f958b950aa5dcefee6`, job `140920931101`: completed/success. 기존 18개 및 신규 Parallel information weighting and dependence-cluster neural memory를 포함한 19개 검증 step 모두 success. [CI 기록](../research/results/math-parallel-pilot-v0.7-ci.json). 고정 수학 fixture의 독립 실행 확인이며 실제 독립성 식별, 학습된 정보 가중치, fitting, LLM 실행, 성능 우위 또는 M3 완료의 증거는 아니다.
